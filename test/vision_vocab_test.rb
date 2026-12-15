require 'minitest/autorun'
require_relative 'vision_support'

# Checks piecewise tokenization against the real Qwen4 vocabulary. It needs the
# model file, so it runs only with CITRON_MODEL=<first GGUF shard> (run it under
# tools/gpu.sh: loading even a vocabulary initializes the llama.cpp backends).
class VisionVocabTest < Minitest::Test
  MODEL = ENV['CITRON_MODEL']

  def setup
    skip 'set CITRON_MODEL to the text GGUF to run' unless MODEL && File.file?(MODEL)
    @vocab = Citron::Vocab.open(MODEL)
  end

  def teardown
    Citron::Vocab.close(@vocab) if @vocab
  end

  def test_constants_match_the_vocabulary
    names = {'<|vision_start|>' => Citron::VISION_START, '<|vision_end|>' => Citron::VISION_END,
             '<|image_pad|>' => Citron::IMAGE_PAD}
    names.each { |text, id| assert_equal [id], Citron::Vocab.tokens(@vocab, text) }
  end

  def test_pieces_tokenize_like_the_whole_prompt
    vision = VisionSupport::Vision.new
    images = [VisionSupport.image(3, 2, 'a'), VisionSupport.image(1, 4, 'b'), VisionSupport.image(2, 2, 'c')]
    texts = ['Compare the word', 's ', "  \n\nwith ", '42', ' über 😀', '']
    contents = [{'type' => 'text', 'text' => texts[0]}, VisionSupport.part(images[0]),
                {'type' => 'text', 'text' => texts[1]}, {'type' => 'text', 'text' => texts[2]},
                VisionSupport.part(images[1]), VisionSupport.part(images[2]), {'type' => 'text', 'text' => texts[3] + texts[4]}]
    messages = [{'role' => 'system', 'content' => 'Look carefully.'}, {'role' => 'user', 'content' => contents}]
    %w[off high].each do |effort|
      sampling = Citron::Sampling.new(reasoning: effort)
      chat = Citron::Chat.new(messages, [], 'auto', vision: vision)
      ids, media = chat.encode(sampling, @vocab)
      text = chat.prompt(sampling)
      marker = text[/<__citron_media_\h+__>/]
      whole = text.split(marker, -1).each_with_index.map do |piece, i|
        media[i] ? piece + '<|image_pad|>' * media[i].rows : piece
      end.join
      assert_equal Citron::Vocab.tokens(@vocab, whole), ids
      assert_equal [6, 4, 4], media.map(&:rows)
      media.each do |m|
        assert_equal Citron::VISION_START, ids[m.slot - 1]
        assert_equal [Citron::IMAGE_PAD] * m.rows, ids[m.range]
        assert_equal Citron::VISION_END, ids[m.slot + m.rows]
      end
      assert_equal 14, ids.count(Citron::IMAGE_PAD)
    end
  end
end
