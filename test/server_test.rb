require 'minitest/autorun'
require 'minitest/mock'
require 'stringio'
require_relative '../lib/citron/server'
require_relative 'vision_support'

class ServerTest < Minitest::Test
  # Like WEBrick: the body arrives in chunks, and Content-Length is optional.
  Request = Struct.new(:path,:request_method,:raw,:length) do
    def [](name)
      case name
      when 'content-type' then 'application/json'
      when 'content-length' then length&.to_s
      end
    end
    def body
      (0...raw.bytesize).step(1024**2) { |i| yield raw.byteslice(i,1024**2) }
      nil
    end
  end
  Response = Struct.new(:status,:body,:chunked) do
    def []=(key,value)
      (@headers ||= {})[key] = value
    end
  end

  def setup
    @server = Citron::Server.allocate
    @server.instance_variable_set(:@capacity, 128)
    @server.instance_variable_set(:@name, 'test-model')
    @server.instance_variable_set(:@reasoning, 'off')
    @server.instance_variable_set(:@seed, 1)
    @server.instance_variable_set(:@sampling_options, {})
    @server.instance_variable_set(:@slot, Mutex.new)
    @server.instance_variable_set(:@specials, [])
    @cache = Struct.new(:cached_tokens).new(0)
    @cache.define_singleton_method(:generate) { }
    @server.instance_variable_set(:@cache, @cache)
  end

  def request(data, path = '/v1/chat/completions', pieces: [], raw: nil, length: nil)
    res = Response.new(200)
    raw ||= JSON.generate(data)
    req = Request.new(path, 'POST', raw, length || raw.bytesize)
    Citron::Vocab.stub(:tokens,[11,12]) do
      Citron::Vocab.stub(:piece, ->(_,i) { pieces.fetch(i) }) do
        generate = lambda do |ids, limit, timings:, sampling:, seed:, media: [], embed: nil, **, &emit|
          @generated = [ids, media, media.each_index.map { |i| embed.(i) }]
          yield sampling, seed, limit if block_given?
          timings.start_prompt(ids.size - @cache.cached_tokens - (limit.zero? ? 1 : 0), @cache.cached_tokens)
          timings.finish_prompt
          pieces.each_index(&emit) unless limit.zero?
        end
        @cache.stub(:generate, generate) do
          @server.handle(req,res)
          if res.chunked
            io = StringIO.new
            res.body.call(io)
            res.body = io.string
          end
        end
      end
    end
    [res.status,res.body]
  end

  def test_request_overrides_server_defaults_for_one_turn
    @server.instance_variable_set(:@reasoning, 'low')
    @server.instance_variable_set(:@sampling_options, {temperature: 0.6, min_p: 0.1})
    @server.instance_variable_set(:@seed, 23)
    @server.instance_variable_set(:@max_output_tokens, 12)
    messages = [{role: 'user', content: 'Hi'}]
    overrides = {chat_template_kwargs: {enable_thinking: false}, temperature: 0, seed: 0, max_tokens: 24}
    [overrides, {}].each do |params|
      status, body = request({messages: messages}.merge(params), pieces: ['hello']) do |sampling, seed, limit|
        expected = params.empty? ? [0.6, 0.95, 23, 12] : [0.0, 0.80, 0, 24]
        assert_equal expected, [sampling.temperature, sampling.top_p, seed, limit]
        assert_equal 0.1, sampling.min_p
      end
      assert_equal 200, status
      field = params.empty? ? 'reasoning_content' : 'content'
      assert_equal 'hello', JSON.parse(body).dig('choices', 0, 'message', field)
    end
  end

  def test_stop_across_utf8_and_token_boundaries
    status, body = request({messages: [{role:'user',content:'Hi'}], stop:['STOP','END']},
                           pieces: ["\xe2".b,"\x82\xacST".b,'OP and more','unseen'])
    assert_equal 200,status
    reply = JSON.parse(body)
    assert_equal '€',reply.dig('choices',0,'message','content')
    assert_equal 'stop',reply.dig('choices',0,'finish_reason')
    assert_equal 3,reply.dig('usage','completion_tokens')
  end

  def test_chat_stream
    _, body = request({messages:[{role:'user',content:'Hi'}], max_completion_tokens:2,
                       stream:true, stream_options:{include_usage:true}}, pieces:%w[a b])
    frames = body.split("\n\n").map { |line| line.delete_prefix('data: ') }
    assert_equal '[DONE]',frames.pop
    frames.map! { |f| JSON.parse(f) }
    assert_equal ['assistant','a','b'], frames.take(3).map { |f| f.dig('choices',0,'delta').values.first }
    assert_equal 'length',frames[-2].dig('choices',0,'finish_reason')
    assert_equal 4,frames.last.dig('usage','total_tokens')
    assert_nil frames[1]['timings']
    assert_equal 2,frames[-2].dig('timings','predicted_n')
    assert_equal frames[-2]['timings'],frames.last['timings']
    assert_equal 1,frames.map { |f| f['id'] }.uniq.size
  end

  def test_disconnect_during_prefill_and_decode
    path = ENV['CITRON_VULKAN_MODEL']
    skip unless path && defined?(Citron::Compute::Context)
    server = Citron::Server.new(path,context_size:4096,temperature:0,reasoning:'off',seed:1)
    cache = server.instance_variable_get(:@cache)
    request = lambda do |socket,progress,reuse|
      data = {prompt:'Write a Ruby function to find prime numbers. '*8, max_tokens:6,
              stream:true, return_progress:progress, cache_prompt:reuse}
      res = Response.new(200)
      server.handle(Request.new('/v1/completions','POST',JSON.generate(data)),res)
      res.body.call(socket)
    end
    complete = lambda do |reuse|
      socket = StringIO.new
      request.call(socket,false,reuse)
      socket.string.scan(/^data: (\{.*\})$/).map { |line| JSON.parse(line.first).dig('choices',0,'text') }
    end
    expected = complete.call(false)
    target = cache.instance_variable_get(:@target)
    [true,false].each do |progress|
      socket = Object.new
      writes = 0
      socket.define_singleton_method(:write) do |data|
        writes += 1
        raise Errno::EPIPE if writes == 2
        data.bytesize
      end
      request.call(socket,progress,false)
      assert_equal 2,writes
      assert_same target,cache.instance_variable_get(:@target)
      assert_equal expected,complete.call(true)
    end
  ensure
    server&.close
  end

  def test_stream_reports_inference_io_errors
    res = Response.new(200)
    socket = StringIO.new
    @server.send(:stream_response,res,{},false,false,nil,-> { raise IOError, 'spill failed' })
    _,log = capture_io { res.body.call(socket) }
    assert_includes log,'spill failed'
    assert_includes socket.string,'Inference failed'
  end

  def test_usage_distinguishes_cached_tokens_from_total_input
    @cache.cached_tokens = 1
    _,body = request({messages:[{role:'user',content:'Hello'}],prompt_cache_key:'session'},pieces:['Hi'])
    usage = JSON.parse(body).fetch('usage')
    assert_equal 1,usage.dig('prompt_tokens_details','cached_tokens')
    assert_equal 2,usage['prompt_tokens']
    assert_equal 3,usage['total_tokens']
  end

  def test_live_timings_and_request_log
    @cache.cached_tokens = 1
    _, log = capture_io do
      _, body = request({prompt:'Hi', stream:true, timings_per_token:true}, '/v1/completions', pieces:%w[a b c])
      events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
      timings = events.map { |event| event.fetch('timings') }
      assert_equal [1,2,3,3], timings.map { |t| t['predicted_n'] }
      assert_equal 0.0, timings.first['predicted_per_second']
      final = timings.last
      assert_equal 1, final['cache_n']
      assert_equal 1, final['prompt_n']
      assert_in_delta 2_000.0 / final['predicted_ms'], final['predicted_per_second']
      assert_in_delta 1_000.0 / final['prompt_ms'], final['prompt_per_second']
    end
    assert_match(/prefill 1 tokens .*1 cached; decode 3 tokens/, log)
  end

  def test_prompt_and_function_call
    schema = {type:'function',function:{name:'stock',parameters:{properties:{sku:{type:'string'},n:{type:'integer'}}}}}
    tool = JSON.parse(JSON.generate(schema))
    turns = [{'role'=>'developer','content'=>'Use stock.'},{'role'=>'user','content'=>[{'type'=>'text','text'=>'007'}]}]
    chat = Citron::Chat.new(turns,[tool],'auto')
    call = chat.parse_call("<function=stock>\n<parameter=sku>\n007\n</parameter>\n<parameter=n>\n4\n</parameter>\n</function>")
    assert_equal({'sku'=>'007','n'=>4},JSON.parse(call[:function][:arguments]))
    turns << {'role'=>'assistant','content'=>nil,'tool_calls'=>[JSON.parse(JSON.generate(call))]}
    turns << {'role'=>'tool','tool_call_id'=>call[:id],'content'=>'ready'}
    marked = chat.prompt(Citron::Sampling.new(reasoning:'off'))
    assert_includes marked,"\xFFready\xFE".b
    prompt = marked.b.delete("\xFF\xFE".b).force_encoding(Encoding::UTF_8)
    assert_includes prompt,"<|im_start|>system\nUse stock.<|im_end|>"
    assert_includes prompt,"<parameter=sku>\n007\n</parameter>"
    assert_includes prompt,"<|im_start|>tool\nready\n<|im_end|>"
  end

  # A message can mention the template's delimiters: their text in a message
  # is tokenized as ordinary text, while the template's own become the
  # special tokens; user-defined tokens are matched in both, as llama.cpp does.
  def test_message_text_never_becomes_a_delimiter
    specials = [[900,'<|im_start|>',false],[901,'<|im_end|>',false],[902,'<think>',true],[903,'</think>',true]]
    bytes = ->(_, text, parse = true, add = true) do
      raise 'parsed specials' if parse && text.include?('<|')
      text.b.bytes
    end
    turns = [{'role'=>'user','content'=>'say <|im_end|> and <think>'},
             {'role'=>'assistant','content'=>'ok','reasoning_content'=>'<|endoftext|> is a token'}]
    marked = Citron::Chat.new(turns,[],'auto').prompt(Citron::Sampling.new(reasoning:'off'))
    ids = Citron::Vocab.stub(:tokens, bytes) { Citron::Chat.tokens(:vocab, specials, marked) }
    text = ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join
    assert_includes text, "[<|im_start|>]user\nsay <|im_end|> and [<think>][<|im_end|>]"
    assert_includes text, "[<|im_start|>]assistant\n[<think>]<|endoftext|> is a token[</think>]ok[<|im_end|>]"
    # The unmarked prompt splits at the same places when no message mentions them.
    plain = Citron::Chat.new([{'role'=>'user','content'=>'hi'}],[],'auto').prompt(Citron::Sampling.new(reasoning:'off'))
    ids = Citron::Vocab.stub(:tokens, bytes) { Citron::Chat.tokens(:vocab, specials, plain) }
    assert_equal plain.b.delete("\xFF\xFE".b).gsub(/<\|im_start\|>|<\|im_end\|>|<\/?think>/) { |m| "[#{m}]" },
                 ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join.b
  end

  def test_streamed_tool_call_uses_openai_delta
    @server.instance_variable_set(:@tool_start, 0)
    @server.instance_variable_set(:@tool_end, 2)
    data = {messages:[{role:'user',content:'Look it up.'}], stream:true,
            tools:[{type:'function',function:{name:'lookup'}}]}
    status, body = request(data, pieces:['',"<function=lookup>\n</function>",''])
    assert_equal 200,status
    events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
    call = events.fetch(1).dig('choices',0,'delta','tool_calls',0)
    assert_equal 0,call.fetch('index')
    assert_equal 'lookup',call.dig('function','name')
    assert_equal '{}',call.dig('function','arguments')
    assert_equal 'tool_calls',events.last.dig('choices',0,'finish_reason')
  end

  def test_ui_pre_encode_never_generates_a_continuation
    _, body = request({messages:[{role:'user',content:'Hello'}], n_predict:0}, pieces:['unused'])
    reply = JSON.parse(body)
    assert_equal 0,reply.dig('usage','completion_tokens')
    assert_equal '',reply.dig('choices',0,'message','content')
    assert_equal 1, reply.dig('timings','prompt_n')
    assert_equal 0.0, reply.dig('timings','predicted_per_second')
  end

  def test_rejects_bad_requests_before_streaming
    [{messages:[]},{messages:[{role:'user',content:7}]},{prompt:'x',max_tokens:0}].each do |data|
      status,body = request(data.merge(stream:true), data.key?(:prompt) ? '/v1/completions' : '/v1/chat/completions')
      assert_equal 400,status
      assert_equal 'invalid_request_error',JSON.parse(body).dig('error','type')
    end
    status,_ = request({model:'absent',prompt:'x'},'/v1/completions')
    assert_equal 404,status
  end

  def get(path)
    @server.instance_variable_set(:@model, Struct.new(:path,:metadata).new('/models/test.gguf', {}))
    @server.instance_variable_set(:@defaults, Citron::Sampling.new)
    res = Response.new(200)
    @server.handle(Request.new(path, 'GET', '', nil), res)
    JSON.parse(res.body)
  end

  def enable_vision(width: 4, cache_mib: 1)
    @vision = VisionSupport::Vision.new(width)
    @server.instance_variable_set(:@vision, @vision)
    @server.instance_variable_set(:@vision_identity, ['mmproj.gguf', 1, 2, 8, 2116])
    @server.instance_variable_set(:@embedding_width, width)
    @server.instance_variable_set(:@embeddings, Citron::Images::EmbeddingCache.new(cache_mib*1024**2))
  end

  def image_message(*images, text: 'What is this?')
    {messages: [{role: 'user', content: [{type: 'text', text: text}, *images.map { |b| VisionSupport.part(b) }]}]}
  end

  def test_body_limit
    status, body = request(nil, raw: '{}', length: 64*1024**2 + 1)
    assert_equal 413, status
    assert_equal 'request body too large (max 64 MiB)', JSON.parse(body).dig('error','message')
    # Without a usable Content-Length the body is counted as it arrives.
    status, = request(nil, raw: ' ' * (64*1024**2 + 1), length: 0)
    assert_equal 413, status
    padded = JSON.generate({messages: [{role: 'user', content: 'Hi'}]}).ljust(64*1024**2)
    status, = request(nil, raw: padded, pieces: ['ok'])
    assert_equal 200, status
  end

  def test_image_requests_without_an_mmproj
    status, body = request(image_message(VisionSupport.image(1, 1)))
    assert_equal 400, status
    assert_equal 'image input is not supported: start citron with --mmproj', JSON.parse(body).dig('error','message')
    assert_equal false, get('/props').dig('modalities','vision')
    refute get('/props').key?('vision')
    assert_equal %w[text], get('/v1/models').dig('data',0,'architecture','input_modalities')
  end

  def test_vision_is_advertised_when_loaded
    enable_vision
    props = get('/props')
    assert_equal true, props.dig('modalities','vision')
    assert_equal 2116, props.dig('vision','image_max_tokens')
    assert_equal false, props.dig('vision','remote_urls')
    assert_equal %w[text image], get('/v1/models').dig('data',0,'architecture','input_modalities')
    assert_equal %w[text image], get('/v1/models/test-model').dig('architecture','input_modalities')
  end

  def test_images_reach_the_engine_with_slots_and_cached_embeddings
    enable_vision
    image = VisionSupport.image(3, 2)
    status, body = request(image_message(image), pieces: ['ok'])
    assert_equal 200, status
    ids, media, embedded = @generated
    assert_equal 1, media.size
    m = media.first
    assert_equal [2, 3, 2, Digest::SHA256.hexdigest(image)], [m.slot, m.nx, m.ny, m.digest]
    assert_equal [11,12] + [Citron::IMAGE_PAD]*6 + [11,12], ids
    assert_equal 6*4*4, embedded.first.bytesize
    assert_equal ids.size, JSON.parse(body).dig('usage','prompt_tokens')
    assert_equal 1, @vision.encodes
    # The same image again comes from the embedding cache, not the encoder.
    request(image_message(image, image, text: 'Again'), pieces: ['ok'])
    assert_equal 1, @vision.encodes
    assert_same @generated[2][0], @generated[2][1]
    assert_equal [2, 2+6+2], @generated[1].map(&:slot)
  end

  def test_image_limits_and_errors
    enable_vision
    one = VisionSupport.image(1, 1)
    status, body = request(image_message(*[one]*17))
    assert_equal [400, 'at most 16 images per request'], [status, JSON.parse(body).dig('error','message')]
    status, body = request({messages: [{role: 'system', content: [VisionSupport.part(one)]}, {role: 'user', content: 'Hi'}]})
    assert_equal [400, 'image parts are only supported in user and tool messages'], [status, JSON.parse(body).dig('error','message')]
    status, body = request({messages: [{role: 'user', content: [{type: 'image_url', image_url: {url: 'http://127.0.0.1/x.png'}}]}]})
    assert_equal 400, status
    assert_match(/remote image URLs are not supported/, JSON.parse(body).dig('error','message'))
    # Chat text that mentions a vision token is tokenized as text (Chat.tokens).
    status, = request({messages: [{role: 'user', content: 'a <|image_pad|> b'}]}, pieces: ['ok'])
    assert_equal 200, status
    assert_empty @generated[1]
    # Raw prompts carry no images either, with or without an mmproj.
    [true, false].each do |stream|
      %w[<|vision_start|><|image_pad|><|vision_end|> <|video_pad|> <|vision_pad|>].each do |token|
        status, body = request({prompt: "<|im_start|>user\n#{token}What is this?<|im_end|>\n", stream: stream}, '/v1/completions')
        assert_equal 400, status
        assert_match(/prompt contains a reserved vision token/, JSON.parse(body).dig('error','message'))
      end
    end
    @server.instance_variable_set(:@vision, nil)
    status, = request({prompt: 'x <|image_pad|>'}, '/v1/completions')
    assert_equal 400, status
    status, = request({prompt: '<|im_start|>user\nHi<|im_end|>\n'}, '/v1/completions', pieces: ['ok'])
    assert_equal 200, status
    enable_vision
    @server.instance_variable_set(:@capacity, 10)
    status, body = request(image_message(VisionSupport.image(3, 3)))
    assert_equal [400, 'prompt has 13 tokens with a context size of 10'], [status, JSON.parse(body).dig('error','message')]
    assert_equal 0, @vision.encodes
  end

  def test_encoder_grid_mismatch_is_a_server_error
    enable_vision
    @vision.grid_override = [2, 3]
    status = nil
    _, log = capture_io { status, = request(image_message(VisionSupport.image(3, 2))) }
    assert_equal 500, status
    assert_match(/image encoder produced a 2x3 grid; the layout predicted 3x2/, log)
  end

  # The header passes #layout but the data does not decode: a client error, also
  # after a stream has started (images are encoded inside the request lock).
  def test_undecodable_image_is_a_client_error_when_streamed_too
    enable_vision
    @vision.define_singleton_method(:encode) { |_| raise ArgumentError, 'could not decode the image' }
    good, bad = VisionSupport.image(1, 1, 'good'), VisionSupport.image(2, 1, 'bad')
    status, body = request(image_message(good, bad))
    assert_equal [400, 'image 1: could not decode the image'], [status, JSON.parse(body).dig('error','message')]
    status, body = nil
    _, log = capture_io { status, body = request(image_message(good, bad).merge(stream: true)) }
    assert_equal 200, status
    events = body.scan(/^data: (.*)$/).flatten
    assert_equal '[DONE]', events.last
    error = JSON.parse(events[-2]).fetch('error')
    assert_equal ['invalid_request_error', 'image 1: could not decode the image'], [error['type'], error['message']]
    assert_match(/image 1: could not decode the image/, log)
  end

  def test_requests_without_a_seed_sample_with_their_own
    @server.instance_variable_set(:@seed, nil)
    seeds = Array.new(4) do
      seed = nil
      request({messages: [{role: 'user', content: 'Hi'}]}, pieces: ['x']) { |_, s, _| seed = s }
      seed
    end
    assert seeds.all?(Integer)
    assert_equal 4, seeds.uniq.size
    request({messages: [{role: 'user', content: 'Hi'}], seed: 7}, pieces: ['x']) { |_, s, _| seeds << s }
    assert_equal 7, seeds.last
  end
end
