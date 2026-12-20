require 'json'
require 'securerandom'
require 'webrick'
require_relative '../citron'
require_relative 'chat'
require_relative 'prompt_cache'

module Citron
  class Server
    class Timings
      attr_reader :predicted_n
      # Called with llama.cpp's prompt_progress fields during prefill.
      attr_accessor :on_progress

      def start_prompt(fresh, cached)
        @prompt_n, @cache_n = fresh, cached
        @predicted_n = 0
        @start = clock
        @processed = cached
        report_progress
      end

      def advance_prompt(n)
        @processed += n
        report_progress
      end

      def finish_prompt
        @decode_start = clock
        @processed = @cache_n + @prompt_n
        report_progress
      end

      private def report_progress
        @on_progress&.call(total: @cache_n + @prompt_n, cache: @cache_n, processed: @processed,
                           time_ms: (clock - @start).round)
      end

      def record_token
        @predicted_n += 1
        @last_token = clock
      end

      def to_h
        prompt_ms = @prompt_n.positive? ? @decode_start - @start : 0.0
        steps = [@predicted_n - 1, 0].max
        decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
        {cache_n: @cache_n, prompt_n: @prompt_n, prompt_ms: prompt_ms,
         prompt_per_token_ms: @prompt_n.positive? ? prompt_ms / @prompt_n : 0.0,
         prompt_per_second: prompt_ms.positive? ? 1000 * @prompt_n / prompt_ms : 0.0,
         predicted_n: @predicted_n, predicted_ms: decode_ms,
         predicted_per_token_ms: steps.positive? ? decode_ms / steps : 0.0,
         predicted_per_second: decode_ms.positive? ? 1000 * steps / decode_ms : 0.0}
      end

      private def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
    end

    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @emit.call(@pending[0,at]) if at.positive?
          return false
        end
        keep = @stops.map do |s|
          [s.size-1, @pending.size].min.downto(1).find { |n| @pending.end_with?(s[0,n]) } || 0
        end.max || 0
        n = @pending.size - keep
        @emit.call(@pending.slice!(0,n)) if n.positive?
        true
      end

      def finish
        @pending << @decoder.finish.encode('UTF-8')
        @emit.call(@pending) unless @pending.empty?
      end
    end

    UI_DIRS = %w[deps/llama.cpp/ui/apps/chat/dist build/citron-ui/dist].map { |p| File.expand_path("../../#{p}", __dir__) }.freeze
    SAMPLE_FIELDS = %w[temperature reasoning_temperature top_k top_p min_p presence_penalty repetition_penalty].freeze
    MAX_BODY = 64 * 1024**2
    BodyTooLarge = Class.new(StandardError)

    def self.listen(path, host: '127.0.0.1', port: 8080, **options)
      ui = UI_DIRS.find { |dir| File.file?(File.join(dir, 'index.html')) }
      raise ArgumentError, 'Build the llama.cpp chat UI with rake chat_ui' unless ui
      app = new(path, **options)
      server = app.http(host, port, ui)
      yield server if block_given?
      url_host = host.include?(':') ? "[#{host}]" : host
      warn "Citron chat UI at http://#{url_host}:#{port}/"
      server.start
    ensure
      app&.close
    end

    def initialize(path, context_size:, draft: nil, looped: nil, langfix: false, gpu_index: nil, cache_sessions: 4, cache_ram: 8192,
                   cache_storage: :ram, mmproj: nil, image_cache: 256, model_id: nil, sampled_window: true, lookup: true,
                   reasoning: Sampling::DEFAULT_EFFORT, seed: nil, max_output_tokens: nil, **sampling_options)
      @reasoning, @seed, @max_output_tokens = reasoning, seed, max_output_tokens
      @sampling_options = sampling_options
      @defaults = Sampling.new(reasoning: reasoning, draft: draft, **sampling_options)
      @model = GGUF.new(path)
      Compute.gpu_index = gpu_index
      @capacity = context_size || Generation.fit_context(@model, draft: draft, looped: looped)
      Generation.validate_model(@model, @capacity)
      @name = model_id || @model.metadata.fetch('general.name', File.basename(path, '.gguf'))
      raise ArgumentError, 'image cache size must be nonnegative' if image_cache.negative?
      @embeddings = Images::EmbeddingCache.new(image_cache*1024**2)
      @embedding_width = @model.metadata.fetch('qwen4exp.embedding_length')
      if mmproj
        require_relative 'image_encoder'
        @vision = ImageEncoder.new(mmproj, @model)
        @vision_identity = @vision.identity
      end
      @draft, @gpu_index = draft, gpu_index
      @vocab = Vocab.open(path)
      @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
      # Longest first, the order in which llama.cpp matches them.
      @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
      @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
      @cache = PromptCache.new(@model,@vocab,@capacity,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu_index,sessions:cache_sessions,ram_mib:cache_ram,
                               storage:cache_storage,encoder:@vision,sampled_window:sampled_window,lookup:lookup)
      @slot = Mutex.new
      @created = Time.now.to_i
    end

    def close
      # The cache detaches the encoder from its graph before freeing it.
      @cache.close
      @vision.close if @vision.respond_to?(:close)
      Vocab.close(@vocab)
    end

    def http(host, port, ui)
      server = WEBrick::HTTPServer.new(BindAddress: host, Port: port, DocumentRoot: ui, AccessLog: [],
        DirectoryIndex: ['index.html'], MimeTypes: WEBrick::HTTPUtils::DefaultMimeTypes.merge(
          'webmanifest'=>'application/manifest+json', 'mjs'=>'application/javascript', 'wasm'=>'application/wasm'))
      %w[/v1 /props /slots /health /tools].each do |prefix|
        server.mount_proc(prefix) { |req,res| handle(req,res) }
      end
      server
    end

    def handle(req, res)
      res['Content-Type'] = 'application/json'
      route = req.path
      method = req.request_method
      model = {id: @name, object: 'model', created: @created, owned_by: 'citron',
               architecture: {input_modalities: @vision ? %w[text image] : %w[text], output_modalities: %w[text]}}
      result = case route
               when '/health' then {status: 'ok'}
               when '/props' then properties
               when '/tools' then []
               when '/slots' then [{id: 0, is_processing: @slot.locked?, n_ctx: @capacity}]
               when '/v1/models' then {object: 'list', data: [model]}
               when "/v1/models/#{@name}" then model
               when '/v1/chat/completions', '/v1/completions'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return error(res, 415, 'Expected application/json') unless req['content-type'].to_s.split(';').first == 'application/json'
                 data = JSON.parse(request_body(req))
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && data['model'] != @name
                 return completion(res, data, route == '/v1/chat/completions', req['x-conversation-id'])
               else return error(res, 404, 'Unknown endpoint')
               end
      return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
      res.body = JSON.generate(result)
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON')
    rescue BodyTooLarge
      res.keep_alive = false if res.respond_to?(:keep_alive=)
      error(res, 413, "request body too large (max #{MAX_BODY / 1024**2} MiB)")
    rescue ArgumentError => e
      error(res, 400, e.message)
    rescue StandardError => e
      warn "citron: #{e.full_message}"
      error(res, 500, 'Inference failed')
    end

    private

    # The body is counted while it is read, so a chunked upload cannot exceed the
    # limit either. A declared Content-Length above it is refused before reading.
    def request_body(req)
      raise BodyTooLarge if req['content-length'].to_i > MAX_BODY
      body = +''.b
      req.body do |chunk|
        body << chunk
        raise BodyTooLarge if body.bytesize > MAX_BODY
      end
      body
    end

    # Encoder output for one request image, through the embedding LRU. The key
    # names the backend (GPU or CPU, see ImageEncoder#backend), whose outputs
    # differ within tolerance. Called by the prompt cache, inside the request
    # lock, once the target graph is bound and before any prefill.
    def image_embeddings(image)
      backend = @vision.backend(image.nx, image.ny)
      @embeddings.fetch([image.digest, *@vision_identity, backend]) do
        start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        data = Images.encode(@vision, image, @embedding_width)
        used = @vision.last_backend
        warn format('citron: encoded a %dx%d image grid (%d rows) on the %s in %.3f s', image.nx, image.ny, image.rows,
                    used.start_with?('gpu') ? 'GPU' : 'CPU', Process.clock_gettime(Process::CLOCK_MONOTONIC) - start)
        data
      end
    end

    def properties
      props = {role: 'model', model_alias: @name, model_path: File.basename(@model.path), total_slots: 1,
       modalities: {vision: !!@vision, audio: false, video: false},
       chat_template: @model.metadata['tokenizer.chat_template'],
       chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
       default_generation_settings: {n_ctx: @capacity, params: {reasoning_effort: @reasoning, seed: @seed || -1,
         n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
         top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
         presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
      return props unless @vision
      props.merge(vision: {image_min_tokens: Images::MIN_TOKENS, image_max_tokens: Images::MAX_TOKENS,
                           max_images: Images::MAX_IMAGES, max_image_bytes: Images::MAX_BYTES,
                           formats: Images::FORMATS, remote_urls: false,
                           embedding_cache: {bytes: @embeddings.bytes, entries: @embeddings.size, budget: @embeddings.budget}})
    end

    def error(res, status, message, code = nil)
      res.status = status
      res.body = JSON.generate(error: {message: message, type: status == 500 ? 'server_error' : 'invalid_request_error', code: code})
    end

    def completion(res, data, chat, conversation_id)
      raise ArgumentError, 'only one choice is supported' unless data.fetch('n',1) == 1
      if data['logprobs'] || (data['logit_bias'] && data['logit_bias'] != {}) || data['echo'] || data['suffix']
        raise ArgumentError, 'log probabilities, logit bias, echo and suffix are unsupported'
      end
      if data['continue_final_message'] || data['add_generation_prompt'] == false
        raise ArgumentError, 'continuing a partial assistant message is unsupported'
      end
      raise ArgumentError, 'only text output is supported' if data['response_format'] && data['response_format'] != {'type'=>'text'}
      raise ArgumentError, 'frequency_penalty is unsupported' unless data.fetch('frequency_penalty',0) == 0
      stream = data.fetch('stream',false)
      raise ArgumentError, 'stream must be boolean' unless [true,false].include?(stream)
      live_timings = data.fetch('timings_per_token', false)
      raise ArgumentError, 'timings_per_token must be boolean' unless [true,false].include?(live_timings)
      progress = data.fetch('return_progress', false)
      raise ArgumentError, 'return_progress must be boolean' unless [true,false].include?(progress)
      options = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
      options[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
      raise ArgumentError, 'sampling parameters must be numeric' unless options.values.all? { |v| v.is_a?(Numeric) }
      raise ArgumentError, 'top_k must be an integer' if options.key?(:top_k) && !options[:top_k].is_a?(Integer)
      if chat
        kwargs = data.fetch('chat_template_kwargs', {})
        raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
        effort = @reasoning
        effort = kwargs['enable_thinking'] ? 'high' : 'off' if kwargs.key?('enable_thinking')
        effort = data['reasoning_effort'] if data['reasoning_effort']
      end
      sampling = Sampling.new(reasoning: effort, draft: @draft, **@sampling_options.merge(options))
      if chat
        conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto'), vision: @vision)
        ids, media = conversation.encode(sampling, @vocab, @specials)
        images = conversation.images
      else
        text = data['prompt']
        raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
        # A raw prompt carries no images, so image rows there would be text
        # embeddings the model reads as a picture (CONTRACT 7: client text with
        # vision tokens is rejected). Images go through chat completions.
        if text.match?(Images::VISION_TOKENS)
          raise ArgumentError, 'prompt contains a reserved vision token (send images as image_url parts to /v1/chat/completions)'
        end
        ids, media, images = Vocab.tokens(@vocab, text), [], []
      end
      room = @capacity - ids.length
      raise ArgumentError, "prompt has #{ids.length} tokens with a context size of #{@capacity}" unless room.positive?
      pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
      limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', @max_output_tokens || room) } }
      limit = room if limit == -1 && !data.key?('max_completion_tokens')
      raise ArgumentError, 'expected a positive integer token limit' unless pre_encode || (limit.is_a?(Integer) && limit.positive?)
      limit = [room, limit].min
      # Without --seed or a seed in the request, each request samples with its own.
      seed = data.fetch('seed') { @seed || SecureRandom.random_number(1 << 31) }
      raise ArgumentError, 'seed must be an integer' unless seed.is_a?(Integer)
      stops = data['stop'] || []
      stops = [stops] if stops.is_a?(String)
      raise ArgumentError, 'stop expects up to four nonempty strings' unless stops.is_a?(Array) && stops.size <= 4 && stops.all? { |s| s.is_a?(String) && !s.empty? }
      stream_options = data.fetch('stream_options', {})
      raise ArgumentError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)

      base = {id: "#{chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", model: @name, created: Time.now.to_i,
              object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'}
      cache_key = data.fetch('prompt_cache_key',conversation_id)
      raise ArgumentError, 'prompt_cache_key must be a string' unless cache_key.nil? || cache_key.is_a?(String)
      reuse = data.fetch('cache_prompt',true)
      raise ArgumentError, 'cache_prompt must be boolean' unless [true,false].include?(reuse)
      timings = Timings.new
      generate = proc do |&emit|
        @slot.synchronize do
          reason, usage = run_completion(timings, ids, media, images, limit, seed, sampling, stops, conversation, chat && effort != 'off', reuse, cache_key, &emit)
          stats = timings.to_h
          warn format("citron %s: prefill %d tokens (%.2f tok/s), %d cached; decode %d tokens (%.2f tok/s)",
                      base[:id], stats[:prompt_n], stats[:prompt_per_second], stats[:cache_n],
                      stats[:predicted_n], stats[:predicted_per_second])
          [reason, usage, stats]
        end
      end
      if stream
        stream_response(res, base, chat, stream_options['include_usage'], live_timings && timings, generate,
                        progress && timings)
      else
        complete_response(res, base, chat, generate)
      end
    end

    def stream_response(res, base, chat, include_usage, live_timings, generate, progress = nil)
      res['Content-Type'] = 'text/event-stream'
      res['Cache-Control'] = 'no-cache'
      res.chunked = true
      res.body = proc do |socket|
        write = lambda do |data|
          socket.write(data)
        rescue Errno::EPIPE, Errno::ECONNRESET, IOError
          raise PromptCache::Cancelled
        end
        send_event = ->(obj) { write.call("data: #{JSON.generate(obj)}\n\n") }
        chunk = lambda do |field, value, finish, stats = nil|
          choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
          event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
          event[:timings] = stats if stats
          send_event.call(event)
        end
        chunk.call(:role, 'assistant', nil) if chat
        # With return_progress, report prefill progress as llama-server does.
        if progress
          progress.on_progress = lambda do |fields|
            choice = chat ? {delta: {}} : {text: ''}
            send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], prompt_progress: fields))
          end
        end
        begin
          reason, usage, stats = generate.call { |field,value| chunk.call(field, value, nil, live_timings && live_timings.to_h) }
        rescue PromptCache::Cancelled
          raise
        rescue Images::InvalidImage => e
          # Images are encoded after the headers went out; report the client's error.
          warn "citron: #{e.message}"
          send_event.call(error: {type: 'invalid_request_error', message: e.message})
          write.call("data: [DONE]\n\n")
          next
        rescue StandardError => e
          warn "citron: #{e.full_message}"
          send_event.call(error: {type: 'server_error', message: 'Inference failed'})
          write.call("data: [DONE]\n\n")
          next
        end
        chunk.call(nil,nil,reason,stats)
        send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
        write.call("data: [DONE]\n\n")
      rescue PromptCache::Cancelled
        # The client closed the stream.
      end
    end

    def complete_response(res, base, chat, generate)
      message = {role: 'assistant', content: +''}
      reason, usage, stats = generate.call do |field,value|
        if field == :tool_calls
          (message[field] ||= []).concat(value.map { |call| call.reject { |key,_| key == :index } })
        else
          (message[field] ||= +'') << value
        end
      end
      message[:content] = nil if message[:tool_calls] && message[:content].empty?
      choice = chat ? {message: message} : {text: message[:content]}
      res.body = JSON.generate(base.merge(choices: [choice.merge(index: 0, finish_reason: reason)], usage: usage, timings: stats))
    end

    def run_completion(timings, ids, media, images, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key)
      field = thinking ? :reasoning_content : :content
      emit = proc { |s| yield field,s }
      output = Output.new(stops, &emit)
      call_bytes = nil
      calls = 0
      reason = catch(:stop) do
        embed = ->(i) { image_embeddings(images.fetch(i)) }
        @cache.generate(ids, limit, sampling: sampling, seed: seed, reuse: reuse, key: cache_key, timings: timings,
                        media: media, embed: embed) do |id|
          timings.record_token
          if call_bytes && id == @tool_end
            body = call_bytes.force_encoding('UTF-8').scrub
            if (call = conversation.parse_call(body))
              yield :tool_calls, [call.merge(index: calls)]
              calls += 1
            else
              throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
            end
            call_bytes = nil
          elsif call_bytes
            call_bytes << Vocab.piece(@vocab,id)
          elsif id == @tool_start && !thinking && conversation && !conversation.tools.empty?
            output.finish
            output = Output.new(stops, &emit)
            call_bytes = +''.b
          elsif thinking && id == @end_thinking
            output.finish
            field = :content
            thinking = false
            output = Output.new(stops, &emit)
          else
            throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
          end
        end
        throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
        output.finish
        if timings.predicted_n == limit
          'length'
        elsif calls.positive?
          'tool_calls'
        else
          'stop'
        end
      end
      [reason, {prompt_tokens: ids.size, prompt_tokens_details: {cached_tokens: @cache.cached_tokens},
                completion_tokens: timings.predicted_n, total_tokens: ids.size + timings.predicted_n}]
    end
  end
end
