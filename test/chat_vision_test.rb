require 'minitest/autorun'
require_relative 'vision_support'

class ChatVisionTest < Minitest::Test
  def setup
    @vision = VisionSupport::Vision.new
    @sampling = Citron::Sampling.new(reasoning: 'off')
  end

  # Vocab.specials of the fake vocabulary, longest first (all control tokens).
  SPECIALS = VisionSupport::SPECIAL.map { |text, id| [id, text, false] }.sort_by { |_, text, _| -text.bytesize }

  # Like llama_tokenize: specials are parsed only when asked.
  TOKENS = ->(_, s, parse = true, _add = true) { parse ? VisionSupport.tokens(s) : s.b.bytes }

  def encode(messages, vision: @vision, tools: [], **options)
    chat = Citron::Chat.new(JSON.parse(JSON.generate(messages)), tools, 'auto', vision: vision, **options)
    Citron::Vocab.stub(:tokens, TOKENS) { chat.encode(@sampling, nil, SPECIALS) + [chat] }
  end

  # The rendered prompt without Chat's message-text marks.
  def unmarked(prompt) = prompt.b.delete("\xFF\xFE".b).force_encoding(Encoding::UTF_8)

  def error(messages, **options) = assert_raises(ArgumentError) { encode(messages, **options) }.message

  def test_text_only_requests_tokenize_the_whole_prompt_as_before
    messages = [{role: 'system', content: 'Be brief.'},
                {role: 'user', content: [{type: 'text', text: 'a'}, {type: 'text', text: 'b'}]}]
    ids, media, chat = encode(messages, vision: nil)
    assert_empty media
    assert_empty chat.images
    prompt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n" \
             "<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n<think></think>"
    assert_equal prompt, unmarked(chat.prompt(@sampling))
    assert_equal VisionSupport.tokens(prompt), ids
  end

  def test_images_render_as_framed_rows_in_message_and_part_order
    first, second = VisionSupport.image(3, 2, 'first'), VisionSupport.image(2, 2, 'second')
    messages = [{role: 'user', content: [{type: 'text', text: 'Compare '}, VisionSupport.part(first),
                                         {type: 'text', text: ' with'}, VisionSupport.part(second)]},
                {role: 'assistant', content: 'Same.'},
                {role: 'user', content: [{type: 'image_url', image_url: VisionSupport.data_uri(first)}]}]
    ids, media, chat = encode(messages)
    rendered = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" \
               "<|im_start|>user\nCompare <|vision_start|>#{'<|image_pad|>' * 6}<|vision_end|> with" \
               "<|vision_start|>#{'<|image_pad|>' * 4}<|vision_end|><|im_end|>\n" \
               "<|im_start|>assistant\n<think></think>Same.<|im_end|>\n" \
               "<|im_start|>user\n<|vision_start|>#{'<|image_pad|>' * 6}<|vision_end|><|im_end|>\n" \
               "<|im_start|>assistant\n<think></think>"
    assert_equal VisionSupport.tokens(rendered), ids
    digests = [first, second, first].map { |b| Digest::SHA256.hexdigest(b) }
    assert_equal digests, media.map(&:digest)
    assert_equal [[3, 2], [2, 2], [3, 2]], media.map { |m| [m.nx, m.ny] }
    assert_equal [first, second, first], chat.images.map(&:bytes)
    media.each do |m|
      assert_nil m.embeddings
      assert_equal Citron::VISION_START, ids[m.slot - 1]
      assert_equal [Citron::IMAGE_PAD] * m.rows, ids[m.range]
      assert_equal Citron::VISION_END, ids[m.slot + m.rows]
    end
    # Spans come from the structure: these are the only image rows.
    assert_equal media.sum(&:rows), ids.count(Citron::IMAGE_PAD)
    assert_equal 3, @vision.layouts
    assert_equal 0, @vision.encodes
  end

  def test_tool_messages_accept_images
    image = VisionSupport.image(1, 2)
    ids, media, = encode([{role: 'user', content: 'Read it.'},
                          {role: 'tool', tool_call_id: 'x', content: [{type: 'text', text: 'ok'}, VisionSupport.part(image)]}])
    assert_equal 1, media.size
    assert_equal VisionSupport.tokens("ok<|vision_start|><|image_pad|><|image_pad|><|vision_end|>\n<|im_end|>"),
                 ids[media[0].slot - 3, 8]
  end

  def test_images_are_rejected_outside_user_and_tool_messages
    part = VisionSupport.part(VisionSupport.image(1, 1))
    %w[system developer assistant].each do |role|
      assert_equal 'image parts are only supported in user and tool messages',
                   error([{role: role, content: [part]}, {role: 'user', content: 'Hi'}])
    end
  end

  def test_without_an_mmproj_image_parts_fail_clearly
    part = VisionSupport.part(VisionSupport.image(1, 1))
    assert_equal 'image input is not supported: start citron with --mmproj', error([{role: 'user', content: [part]}], vision: nil)
  end

  def test_unsupported_parts_and_urls
    %w[input_audio file image video_url input_image].each do |type|
      assert_equal "unsupported content part type '#{type}'; supported: text, image_url",
                   error([{role: 'user', content: [{type: type, image: 'x'}]}])
    end
    assert_equal 'expected a text or image_url content part', error([{role: 'user', content: ['bare']}])
    assert_match(/remote image URLs are not supported/,
                 error([{role: 'user', content: [{type: 'image_url', image_url: {url: 'https://x/y.png'}}]}]))
    assert_match(/file: image URLs are not supported/,
                 error([{role: 'user', content: [{type: 'image_url', image_url: 'file:///tmp/x.png'}]}]))
    assert_match(/image_url.url must be a string/, error([{role: 'user', content: [{type: 'image_url'}]}]))
    assert_match(/image 2 has an unsupported format/,
                 error([{role: 'user', content: [VisionSupport.part(VisionSupport.image(1, 1)),
                                                 VisionSupport.part('GIF8nope')]}]))
  end

  def test_image_count_limit
    part = VisionSupport.part(VisionSupport.image(1, 1))
    _, media, = encode([{role: 'user', content: [part] * 16}])
    assert_equal 16, media.size
    assert_equal 'at most 16 images per request', error([{role: 'user', content: [part] * 9}, {role: 'user', content: [part] * 8}])
    assert_equal 'at most 2 images per request', error([{role: 'user', content: [part] * 3}], max_images: 2)
  end

  # Client text that mentions vision tokens or turn delimiters is tokenized
  # as text (Chat.tokens, upstream 3b5115c): it never becomes an image row or
  # a delimiter, so it is accepted rather than refused.
  def test_vision_tokens_in_client_text_stay_text
    image = VisionSupport.part(VisionSupport.image(1, 1))
    tool = {'type' => 'function', 'function' => {'name' => 'f', 'description' => '<|vision_start|>'}}
    %w[vision_start vision_end vision_pad image_pad video_pad].each do |name|
      token = "<|#{name}|>"
      [[{role: 'user', content: "see #{token}"}],
       [{role: 'user', content: [{type: 'text', text: token}]}],
       [{role: 'user', content: 'x'}, {role: 'assistant', content: 'y', reasoning_content: token}],
       [{role: 'tool', content: token}],
       [{role: 'user', content: [{type: 'text', text: '<|image'}, {type: 'text', text: '_pad|>'}, image]}],
       [{role: 'user', content: [image, {type: 'text', text: '<|im_'}, {type: 'text', text: 'end|>'}]}]].each do |messages|
        ids, media, = encode(messages)
        assert_includes ids.each_cons(token.bytesize).to_a, token.bytes if messages.first[:content] == "see #{token}"
        assert_equal media.sum(&:rows), ids.count(Citron::IMAGE_PAD)
        assert_equal media.size, ids.count(VisionSupport::SPECIAL['<|vision_start|>'])
        # Every <|im_end|> is a template delimiter: one per turn.
        assert_equal messages.size + 1, ids.count(VisionSupport::SPECIAL['<|im_end|>'])
      end
    end
    ids, media, = encode([{role: 'user', content: 'x'}], tools: [tool])
    assert_empty media
    assert_equal 0, ids.count(VisionSupport::SPECIAL['<|vision_start|>'])
    # Text that merely resembles the tokens is fine too.
    _, media, = encode([{role: 'user', content: '<|image pad|> <vision_start>'}])
    assert_empty media
  end
end
