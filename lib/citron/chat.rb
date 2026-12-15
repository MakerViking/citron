require 'json'
require 'securerandom'
require_relative 'sampling'
require_relative 'images'

module Citron
  # Text turns, images and function calls in the Qwen4 GGUF chat template.
  class Chat
    attr_reader :tools, :images

    # vision is the image encoder (anything with #layout(bytes) -> [nx, ny]) or nil
    # when no mmproj is loaded, in which case image parts are rejected.
    def initialize(messages, tools, choice, vision: nil, max_images: Images::MAX_IMAGES)
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      raise ArgumentError, 'tool_choice must be auto or none' unless %w[auto none].include?(choice)
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      @messages = messages
      @vision, @max_images = vision, max_images
      @images = []
      @tools = choice == 'none' ? [] : tools
      @schemas = @tools.to_h do |tool|
        f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
        raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && identifier?(f['name'])
        params = f.fetch('parameters', {})
        raise ArgumentError, 'expected function parameters schema' unless params.is_a?(Hash) && params.fetch('properties',{}).is_a?(Hash)
        [f['name'],params.fetch('properties',{})]
      end
    end

    # The prompt text. Each image renders as <|vision_start|>MARKER<|vision_end|>,
    # where MARKER is random per request; #encode replaces it with image rows.
    def prompt(sampling)
      @images = []
      @marker = Images.marker
      header = "<|im_start|>system\nReasoning effort is set to #{Sampling::DEFAULT_EFFORT}."
      unless @tools.empty?
        header << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        header << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        @tools.each { |tool| header << "#{checked(JSON.generate(tool))}\n" }
        header << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        header << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
      end
      turns = @messages.map do |msg|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        role = msg['role'] == 'developer' ? 'system' : msg['role']
        content = msg['content']
        content = '' if content.nil? && role == 'assistant' && msg['tool_calls'].is_a?(Array)
        content = content.is_a?(Array) ? render_parts(content, role) : checked(content)
        if role == 'assistant'
          content = "<think>#{checked(msg.fetch('reasoning_content','')).strip}</think>#{content.strip}"
          calls = msg.fetch('tool_calls', [])
          raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
          calls.each { |call| content << render_call(call) }
        elsif role == 'tool'
          content += "\n"
        end
        "<|im_start|>#{role}\n#{content}<|im_end|>\n"
      end
      sampling.format_prompt(header + "<|im_end|>\n" + turns.join)
    end

    # Prompt ids and the image list. Without images this is exactly
    # Vocab.tokens(prompt), so text-only requests tokenize as before.
    def encode(sampling, vocab)
      text = prompt(sampling)
      return [Vocab.tokens(vocab, text), []] if @images.empty?
      Images.tokenize(vocab, text, @marker, @images)
    end

    def parse_call(text)
      match = /\A\s*<function=([^>\n]+)>\s*(.*?)\s*<\/function>\s*\z/m.match(text)
      return unless match && (properties = @schemas[match[1]])
      args = {}
      rest = match[2]
      until rest.empty?
        param = /\A<parameter=([^>\n]+)>\n?(.*?)\n?<\/parameter>\s*/m.match(rest)
        return unless param
        key, val = param.captures
        schema = properties[key]
        if schema.is_a?(Hash) && schema['type'] && schema['type'] != 'string'
          begin
            val = JSON.parse(val)
          rescue JSON::ParserError
            # Some schemas allow either strings or other JSON values.
          end
        end
        args[key] = val
        rest = param.post_match
      end
      {id: "call_#{SecureRandom.hex(10)}", type: 'function', function: {name: match[1], arguments: JSON.generate(args)}}
    end

    private

    def identifier?(s) = s.is_a?(String) && !s.empty? && !s.match?(/[<>\r\n]/)

    def checked(text)
      raise ArgumentError, 'expected text message content' unless text.is_a?(String)
      raise ArgumentError, 'message contains a reserved turn delimiter' if text.match?(/<\|(?:im_start|im_end|endoftext)\|>/)
      raise ArgumentError, 'message contains a reserved vision token' if text.match?(Images::VISION_TOKENS)
      text
    end

    # Parts join without a separator, as in the GGUF template. Each run of text
    # between images is checked as a whole, so adjacent parts cannot assemble a
    # special token.
    def render_parts(parts, role)
      texts, frames = [+''], []
      parts.each do |part|
        raise ArgumentError, 'expected a text or image_url content part' unless part.is_a?(Hash)
        case part['type']
        when 'text' then texts.last << checked(part['text'])
        when 'image_url'
          frames << render_image(part, role)
          texts << +''
        else raise ArgumentError, "unsupported content part type '#{part['type']}'; supported: text, image_url"
        end
      end
      texts.map { |text| checked(text) }.zip(frames).join
    end

    def render_image(part, role)
      raise ArgumentError, 'image parts are only supported in user and tool messages' unless %w[user tool].include?(role)
      raise ArgumentError, 'image input is not supported: start citron with --mmproj' unless @vision
      raise ArgumentError, "at most #{@max_images} images per request" if @images.size >= @max_images
      number = @images.size + 1
      @images << Images.image(Images.data_uri_bytes(part['image_url'], number), number, @vision)
      Images.framed(@marker)
    end

    def render_call(call)
      f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
      raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = "<tool_call>\n<function=#{f['name']}>\n"
      args.each do |key,value|
        raise ArgumentError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{key}>\n#{checked(value.is_a?(String) ? value : JSON.generate(value))}\n</parameter>\n"
      end
      result + "</function>\n</tool_call>"
    end
  end
end
