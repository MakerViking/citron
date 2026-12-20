require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def heads = @heads ||= []
    def select_head(candidates, sampling) = heads << [candidates, sampling.presence_penalty, sampling.repetition_penalty]
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot = position
    def media=(list)
      raise 'text target got images' unless list.empty?
    end
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefill(ids, media: [])
      raise 'text target got images' unless media.empty?
      return if ids.empty?
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data, stored_tokens=nil)
      if stored_tokens
        @rows = data.first(n)
      else
        data.concat(@rows.first(n))
      end
    end
  end

  # A target that also records what every attention row was written from: a
  # token id, or [digest, image row, embedding values] for image rows. It keeps
  # the image list as sequence state with the engine's contract
  # (Qwen4Verifier): prefill checks the images before its position against the
  # KV's and adopts the request's list, rewind drops images at or after the
  # rewind position, media= replaces the list for a transferred KV, and step
  # takes no media but uses the live list (recorded per call).
  class MediaTarget < Target
    attr_reader :calls, :media
    def initialize
      super
      @calls = []
      @layout = Citron::MRoPE::Layout.new([])
      @media = []
    end
    def media=(list)
      @layout = Citron::MRoPE::Layout.new(list)
      @media = @layout.media
    end
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @layout = @layout.before(n)
      @media = @layout.media
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n).map { |r| r.is_a?(Array) ? Citron::IMAGE_PAD : r } == @tokens
    end
    def image_rows = @rows.each_with_index.select { |r,_| r.is_a?(Array) }.to_h { |r,s| [s,r] }
    def prefill(ids, media: [])
      layout = Citron::MRoPE::Layout.new(media)
      unless layout.signature(position) == @layout.signature(position)
        raise ArgumentError, 'images before the prefill position differ from the cached sequence'
      end
      @layout = layout
      @media = layout.media
      return if ids.empty?
      @calls << [:prefill, position, ids.size, media]
      n = position
      ids.each_with_index do |id,k|
        s = n+k
        m = media.find { |x| x.range.cover?(s) }
        if m
          raise 'image row without IMAGE_PAD' unless id == Citron::IMAGE_PAD
          raise "missing embeddings for slot #{s}" unless m.embeddings
          r = s-m.slot
          @rows[s] = [m.digest, r, m.embeddings.byteslice(r*8,8).unpack('e*')]
        else
          @rows[s] = id
        end
      end
      @tokens.concat(ids)
      yield n,ids.size if block_given?
    end
    def workspace = [:parent_context, 1024]
    def idle? = true
    def step(id)
      @calls << [:step, position, 1, @layout.signature(position+1)]
      @rows[position] = id
      @tokens << id
      [id,0.0].pack('L<e')
    end
  end

  # Stands in for Citron::ImageEncoder: records attachments and whether the
  # encoder window is open, and names a configurable backend.
  class Encoder
    attr_accessor :name
    attr_reader :events
    def initialize
      @name, @events, @open = 'gpu:1024', [], false
    end
    def attach(parent:, workspace_bytes:, lifetime:, idle:)
      @events << [:attach, parent, workspace_bytes]
      @idle = idle
    end
    def detach = @events << [:detach]
    def backend(_nx, _ny) = @name
    def window
      raise 'nested window' if @open
      raise 'target busy' unless @idle.call
      @open = true
      yield
    ensure
      @open = false
    end
    def open? = @open
  end

  def setup
    @sampling = Citron::Sampling.new
  end

  def test_wide_prefill_uses_expert_geometry_not_display_name
    # The matrix-core widths; without matrix cores (RDNA2) prefill uses 1024.
    Citron::Compute.stub(:matrix?, true) { wide_prefill_widths }
  end

  def wide_prefill_widths
    meta = {'general.file_type'=>23, 'general.name'=>'Bf16', 'qwen4exp.embedding_length'=>2048,
            'qwen4exp.expert_feed_forward_length'=>512, 'qwen4exp.expert_count'=>256, 'qwen4exp.expert_used_count'=>8}
    tensor = Struct.new(:type)
    model = Struct.new(:metadata,:tensors).new(meta, {'blk.0.ffn_gate_exps.weight'=>tensor.new('IQ2_XXS'),
                                                     'blk.0.ffn_down_exps.weight'=>tensor.new('IQ3_S')})
    assert_equal 768, Citron::Qwen4.prefill_batch(32767,model:model)
    assert_equal 4096, Citron::Qwen4.prefill_batch(32768,model:model)
    assert_equal 4096, Citron::Qwen4.prefill_batch(262144,model:model,verifier:true)
    assert_equal 128, Citron::Qwen4.prefill_batch(65536,model:model,looped:true)
    meta['qwen4exp.expert_count'] = 128
    assert_equal 512, Citron::Qwen4.prefill_batch(65536,model:model,verifier:true)
  end

  def test_vulkan_kv_chunks
    skip unless ENV['CITRON_VULKAN_MODEL'] && defined?(Citron::Compute::Context)
    vk = Citron::Compute
    io = Citron::SpillFile.open
    vk.open(4096,File.expand_path('../build/prepare.spv',__dir__)) do |ctx,arena|
      # A final partial chunk and a nonzero file offset exercise both cursors.
      bytes = (1..37).to_a.pack('L*')
      arena[0,bytes.size] = bytes
      vk.check(vk.upload(ctx))
      vk::TransferArena.new(ctx,[[0,16]])
      vk.transfer_kv(ctx,0,0,64,bytes.size,io.fileno,11,false)
      assert_equal bytes,io.pread(bytes.size,11)
      vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true)
      assert_equal bytes,vk.transfer_kv(ctx,512,0,64,bytes.size,nil,nil,false)
      io.truncate(11+bytes.size-1)
      assert_raises(IOError) { vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true) }
    end
  ensure
    io&.close
  end

  def test_vulkan_session_restore
    path = ENV['CITRON_VULKAN_MODEL']
    skip unless path && defined?(Citron::Compute::Context)
    [:file,:ram].each do |storage|
      c = Citron::PromptCache.new(Citron::GGUF.new(path),nil,4096,sessions:2,storage:storage)
      # Exercise a full prompt batch and a tail before switching sessions.
      a = Array.new(69) { |i| 100+i }
      assert_equal 0,warm(c,a,'a')
      target = c.instance_variable_get(:@target)
      expected = [a.last,3].map { |id| target.step(id) }
      assert_equal 0,warm(c,a.reverse,'b')
      kv = c.instance_variable_get(:@parked).first.kv
      if storage == :file
        assert_kind_of File,kv
        assert_equal target.kv_bytes(a.size+1),kv.size
        refute File.exist?(kv.path)
      else
        assert_kind_of Array,kv
        assert_nil c.instance_variable_get(:@spill)
      end
      # First restore a shorter prefix, then the live end of the sequence.
      assert_equal a.size-1,warm(c,a,'a')
      assert_equal expected.first,target.step(a.last)
      assert_equal a.size-1,warm(c,a.reverse,'b')
      assert_equal a.size,warm(c,a+[3],'a')
      assert_equal expected.last,target.step(3)
    ensure
      c&.close
    end
  end

  def test_cached_wide_tails_cover_aligned_remainders_without_changing_short_schedules
    graph = Citron::Qwen4PromptGraph
    [16,511,1024,4095].each do |first|
      modes = graph.tail_modes(4096,first,cached:true)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_equal slots.uniq, slots
      short = graph.tail_modes(4096,first).select { |w,_| w < 128 }
      assert_equal short, modes.select { |w,_| w < 128 }
      (0...4096).step(128) do |n|
        assert_equal 0, widths.take_while { |w| w >= 128 }.reduce(n) { |left,w| left % w }
      end
      assert_empty [2048,1024,512,256,128] - widths
    end
    refute_includes graph.tail_modes(4096,511).map(&:first), 2048
    assert_equal graph.tail_modes(512,511), graph.tail_modes(512,511,cached:true)
  end

  # Checkpoints thin out with distance from the tail. The kept set stays valid
  # as the tail advances, so a dropped position is never needed again, and a
  # rewind of d tokens re-prefills at most max(SPACING, GROWTH*d) tokens.
  def test_checkpoints_thin_out_geometrically_from_the_tail
    spacing = Citron::PromptCache::SPACING
    growth = Citron::PromptCache::GROWTH
    thin = Citron::PromptCache.method(:thin_checkpoints)
    {32 => 12, 128 => 16}.each do |blocks,limit|
      set = []
      tails = (1..blocks).flat_map { |i| [i*spacing-1234, i*spacing] }
      tails.each do |tail|
        kept = thin.(set,tail)
        assert_empty kept - set
        set = kept << tail
        # Every later tail accepts the current set without changes.
        assert_equal set - [tail], thin.(set - [tail],tail) if tail == tails.last
      end
      tail = tails.last
      assert_operator set.size, :<=, limit
      (spacing...tail).step(997) do |r|
        nearest = ([0] + set.select { |n| n <= r }).max
        assert_operator r-nearest, :<=, [spacing, growth*(tail-r)].max
      end
    end
  end

  def with_cache(sessions: 4, ram_mib: 8192, target: Target, encoder: nil)
    cache = Citron::PromptCache.new(nil,nil,32768,sessions:sessions,ram_mib:ram_mib,encoder:encoder)
    @opened = []
    open = ->(*, **options, &ready) { @opened << options; ready.call(@target = target.new) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache }
  ensure
    cache.close
  end

  def warm(cache, ids, key=nil, reuse:true)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key)
    cache.cached_tokens
  end

  def test_wide_cached_graph_keeps_large_tails_after_a_short_first_request
    [31,511,1025,3969].each do |tokens|
      modes = Citron::Qwen4PromptGraph.tail_modes(4096,tokens)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_includes widths, 3968
      assert_includes widths, 1024
      assert_includes widths, 256
      assert_equal slots.uniq, slots
      assert_empty slots & [Citron::Compute::SAVE_STATE,Citron::Compute::LOAD_STATE]
    end
  end

  def test_four_sessions_restore_exact_rows_and_evict_the_least_recently_used
    with_cache do |cache|
      %w[A B C D].each { |k| assert_equal 0,warm(cache,[1,k,3],k) }
      assert_equal 2,warm(cache,[1,'A',9],'A')
      assert_equal 0,warm(cache,[1,'E',3],'E')
      assert_equal 2,warm(cache,[1,'C',3],'C')
      assert_equal 0,warm(cache,[1,'B',3],'B')
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      assert_equal 8192,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3],'A')
      assert_equal 2,warm(cache,[1,2,3,4],'A')
      assert_equal 0,warm(cache,[1,2,3],'B')
      assert_equal 0,warm(cache,[1,2,3],'A')
    end
  end

  def test_parked_sessions_share_one_host_budget
    with_cache(ram_mib:1) do |cache|
      ids = Array.new(27000,7)
      %w[A B C D].each { |key| assert_equal 0,warm(cache,ids,key) }
      assert_equal ids.size-1,warm(cache,ids,'C')
      assert_equal 0,warm(cache,ids,'A')
    end
  end

  def test_automatic_restore_and_model_graph_change
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end

  # Sampling settings select an output head; the graphs are built once, with
  # prompt tails for every remainder, and the live sequence stays on device.
  def test_sampling_changes_switch_heads_without_rebuilding
    with_cache do |cache|
      @sampling = Citron::Sampling.new(temperature:0)
      assert_equal 0,warm(cache,[1,2,3,4])
      target = @target
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4,presence_penalty:1.5)
      assert_equal 3,warm(cache,[1,2,3,4])
      @sampling = Citron::Sampling.new(temperature:0)
      assert_equal 3,warm(cache,[1,2,3,4])
      assert_same target, @target
      assert_equal 1, @opened.size
      assert_equal :any, @opened.first[:prompt_tokens]
      assert_equal [1,0.0], @opened.first.values_at(:candidates,:sampling).then { |k,s| [k,s.presence_penalty] }
      assert_equal [[4,1.5,1.0],[1,0.0,1.0]], target.heads
    end
  end


  # Image prompts: text ids with framed IMAGE_PAD runs, and a fresh media list
  # per request (generate fills in embeddings).
  def image_prompt(before, images, after = 3, gap: 10)
    ids, spec = Array.new(before) { |i| i % 1000 }, []
    images.each do |digest,nx,ny|
      ids << Citron::VISION_START
      spec << [ids.size,nx,ny,digest]
      ids.concat([Citron::IMAGE_PAD]*(nx*ny)) << Citron::VISION_END
      ids.concat(Array.new(gap) { |i| 5000+i })
    end
    ids.concat(Array.new(after) { |i| 9000+i })
    [ids, spec]
  end

  def media(spec) = spec.map { |slot,nx,ny,digest| Citron::Media.new(slot:slot,nx:nx,ny:ny,digest:digest) }

  def embeddings(digest, rows) = Array.new(rows) { |r| [digest.sum, r] }.flatten.pack('e*')

  def warm_images(cache, ids, spec, key=nil, reuse: true, &embed)
    list = media(spec)
    @embedded = []
    embed ||= ->(i) { @embedded << list[i].digest; embeddings(list[i].digest, list[i].rows) }
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key,media:list,embed:embed)
    cache.cached_tokens
  end

  def assert_image_rows(spec, from = 0)
    rows = @target.image_rows
    spec.each do |slot,nx,ny,digest|
      (slot...slot+nx*ny).each do |s|
        next if s < from
        assert_equal [digest,s-slot,[digest.sum.to_f,(s-slot).to_f]], rows.fetch(s), "slot #{s}"
      end
    end
  end

  def test_same_text_with_a_different_image_is_not_reused
    with_cache(target: MediaTarget) do |cache|
      ids, a = image_prompt(10, [['A',4,3]])
      assert_equal 0,warm_images(cache,ids,a)
      assert_equal ['A'],@embedded
      _, b = image_prompt(10, [['B',4,3]])
      assert_equal ids.size, image_prompt(10, [['B',4,3]]).first.size
      # Equal ids, different image: reuse stops before the image and, with no
      # checkpoint there, restarts at 0.
      assert_equal 0,warm_images(cache,ids,b)
      assert_equal ['B'],@embedded
      assert_image_rows(b)
    end
  end

  def test_same_image_is_reused_without_encoding
    with_cache(target: MediaTarget) do |cache|
      ids, a = image_prompt(10, [['A',4,3]])
      assert_equal 0,warm_images(cache,ids,a)
      more = ids[0...-1] + [7,8,9]
      assert_equal ids.size-1,warm_images(cache,more,a)
      assert_empty @embedded
      # The engine still gets the whole list (for M-RoPE), without embeddings.
      _, _, _, list = @target.calls.last
      assert_equal [['A',nil]], list.map { |m| [m.digest,m.embeddings] }
      assert_image_rows(a)
    end
  end

  def test_second_image_is_encoded_and_first_is_not
    with_cache(target: MediaTarget) do |cache|
      ids, a = image_prompt(10, [['A',2,2]], 0)
      assert_equal 0,warm_images(cache,ids,a)
      ids2, ab = image_prompt(10, [['A',2,2],['B',3,1]])
      assert_equal ids.size-1,warm_images(cache,ids2,ab)
      assert_equal ['B'],@embedded
      assert_image_rows(ab)
    end
  end

  def test_restore_inside_an_image_from_a_checkpoint
    with_cache(target: MediaTarget) do |cache|
      # Image rows 8001...8601 straddle the checkpoint at 8192.
      ids, a = image_prompt(8000, [['A',30,20]], 500, gap: 0)
      assert_equal 8001, a[0][0]
      assert_equal 0,warm_images(cache,ids,a)
      edit = ids.dup
      edit[-100] = -1
      @target.calls.clear
      assert_equal 8192,warm_images(cache,edit,a)
      assert_equal ['A'],@embedded
      first = @target.calls.find { |c| c[0] == :prefill }
      assert_equal 8192, first[1]
      assert_image_rows(a)
      # A different image at the same place cannot use the checkpoint inside it.
      _, b = image_prompt(8000, [['B',30,20]], 500, gap: 0)
      assert_equal 0,warm_images(cache,edit,b)
      assert_image_rows(b)
    end
  end

  def test_parked_sessions_keep_their_images
    with_cache(target: MediaTarget) do |cache|
      ids, x = image_prompt(10, [['X',3,3]])
      _, y = image_prompt(10, [['Y',3,3]])
      assert_equal 0,warm_images(cache,ids,x,'A')
      assert_equal 0,warm_images(cache,ids,y,'B')
      assert_equal ids.size-1,warm_images(cache,ids,x,'A')
      assert_empty @embedded
      assert_image_rows(x)
      assert_equal ids.size-1,warm_images(cache,ids,y,'B')
      assert_image_rows(y)
      assert_equal 0,warm_images(cache,ids,y,'A')
      assert_equal ['Y'],@embedded
    end
  end

  def test_parked_session_restores_inside_an_image
    with_cache(target: MediaTarget) do |cache|
      ids, a = image_prompt(8000, [['A',30,20]], 500, gap: 0)
      assert_equal 0,warm_images(cache,ids,a,'K')
      other, o = image_prompt(20, [['O',2,2]])
      assert_equal 0,warm_images(cache,other,o,'L')
      # K is parked with checkpoints at 8192 (inside A) and at its boundary.
      edit = ids.dup
      edit[-100] = -1
      @target.calls.clear
      assert_equal 8192,warm_images(cache,edit,a,'K')
      assert_equal ['A'],@embedded
      assert_equal 8192, @target.calls.find { |c| c[0] == :prefill }[1]
      assert_image_rows(a)
      # L, parked in turn, still holds its own image.
      assert_equal other.size-1,warm_images(cache,other,o,'L')
      assert_empty @embedded
      assert_image_rows(o)
      # Another image in K's place cannot use K's checkpoint inside A.
      _, b = image_prompt(8000, [['B',30,20]], 500, gap: 0)
      assert_equal 0,warm_images(cache,edit,b,'K')
      assert_image_rows(b)
    end
  end

  def test_literal_image_pad_ids_never_match_an_image
    with_cache(target: MediaTarget) do |cache|
      ids, x = image_prompt(10, [['X',2,2]])
      assert_equal 0,warm_images(cache,ids,[])
      assert_equal 0,warm_images(cache,ids,x)
      assert_image_rows(x)
      # The parked text-only history matches exactly again.
      assert_equal ids.size-1,warm_images(cache,ids,[])
      assert_empty @target.image_rows
    end
  end

  def test_encoder_failure_keeps_the_cached_prefix
    with_cache(target: MediaTarget) do |cache|
      ids, a = image_prompt(10, [['A',2,2]])
      assert_equal 0,warm_images(cache,ids,a)
      ids2, ab = image_prompt(10, [['A',2,2],['B',2,2]])
      failing = ->(_) { raise ArgumentError, 'image 2 could not be decoded' }
      assert_raises(ArgumentError) { warm_images(cache,ids2,ab,&failing) }
      target = @target
      assert_equal ids.size-1,warm_images(cache,ids,a)
      assert_same target,@target
      assert_empty @embedded
    end
  end

  def test_text_only_calls_pass_no_media
    with_cache(target: MediaTarget) do |cache|
      warm(cache,[1,2,3,4])
      assert_equal [[:prefill,0,3,[]]], @target.calls
    end
  end

  def step_images(cache, ids, spec, key)
    list = media(spec)
    embed = ->(i) { embeddings(list[i].digest, list[i].rows) }
    Citron::Vocab.stub(:eog?, true) do
      cache.generate(ids,1,sampling:Citron::Sampling.new(temperature:0),seed:1,reuse:true,key:key,media:list,embed:embed) { }
    end
    kind, pos, _, images = @target.calls.last
    assert_equal [:step, ids.size-1], [kind, pos]
    images.map(&:last)
  end

  def test_step_uses_the_prefilled_images
    with_cache(target: MediaTarget) do |cache|
      ids, a = image_prompt(4, [['A',2,1]])
      assert_equal ['A'], step_images(cache, ids, a, nil)
    end
  end

  # Regression: a parked session whose whole prompt is cached (no prefill
  # rows) must step with its own images, not the previously live session's.
  def test_restored_session_with_a_full_hit_steps_with_its_own_images
    @sampling = Citron::Sampling.new(temperature:0)
    with_cache(target: MediaTarget) do |cache|

      ids, x = image_prompt(10, [['X',3,3]])
      _, y = image_prompt(10, [['Y',3,3]])
      assert_equal 0, warm_images(cache,ids,x,'A')
      assert_equal 0, warm_images(cache,ids,y,'B')
      target = @target
      @target.calls.clear
      assert_equal ['X'], step_images(cache, ids, x, 'A')
      assert_equal ids.size-1, cache.cached_tokens
      refute @target.calls.any? { |c| c[0] == :prefill }
      assert_image_rows(x)
      # And the other way round, now that B is the parked one.
      assert_equal ['Y'], step_images(cache, ids, y, 'B')
      assert_equal ids.size-1, cache.cached_tokens
      # Automatic (keyless) restore as well.
      assert_equal 0, warm_images(cache,ids,x)
      assert_equal 0, warm(cache,[7,8,9,10])
      assert_equal ['X'], step_images(cache, ids, x, nil)
      assert_equal ids.size-1, cache.cached_tokens
      assert_same target, @target
    end
  end

  # A restored text-only session never keeps the previous session's images.
  def test_restored_text_session_has_no_images
    with_cache(target: MediaTarget) do |cache|
      ids, x = image_prompt(10, [['X',3,3]])
      text = Array.new(ids.size) { |i| 100+i }
      @sampling = Citron::Sampling.new(temperature:0)
      assert_equal 0, warm(cache,text,'T')
      assert_equal 0, warm_images(cache,ids,x,'I')
      Citron::Vocab.stub(:eog?, true) do
        cache.generate(text,1,sampling:Citron::Sampling.new(temperature:0),seed:1,reuse:true,key:'T') { }
      end
      assert_equal ids.size-1, cache.cached_tokens
      assert_equal [:step, text.size-1, 1, []], @target.calls.last
    end
  end

  # Every encode runs inside the encoder window, before the first prefill of
  # the request, and the encoder follows the target graph's lifetime.
  def test_encodes_precede_the_prefill_inside_the_encoder_window
    encoder = Encoder.new
    with_cache(target: MediaTarget, encoder: encoder) do |cache|
      ids, a = image_prompt(10, [['A',2,2],['B',3,1]])
      seen = []
      embed = lambda do |i|
        seen << [encoder.open?, @target.calls.count { |c| c[0] == :prefill }]
        embeddings('AB'[i], [4,3][i])
      end
      warm_images(cache,ids,a,&embed)
      assert_equal [[true,0],[true,0]], seen
      assert_equal [[:attach,:parent_context,1024]], encoder.events
      # A different sampling configuration keeps the graphs and the encoder.
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      warm(cache,[1,2,3])
      assert_equal [[:attach,:parent_context,1024]], encoder.events
    end
    assert_equal [:detach], encoder.events.last
  end

  # The image identity names the encoder backend: rows from one encoder are
  # never continued or reused under the other.
  def test_image_identity_includes_the_encoder_backend
    encoder = Encoder.new
    with_cache(target: MediaTarget, encoder: encoder) do |cache|
      ids, a = image_prompt(10, [['A',3,3]])
      assert_equal 0,warm_images(cache,ids,a)
      assert_equal ['A/gpu:1024'], @target.media.map(&:digest)
      assert_equal ids.size-1,warm_images(cache,ids,a)
      assert_empty @embedded
      encoder.name = 'cpu'
      assert_equal 0,warm_images(cache,ids,a)
      assert_equal ['A'], @embedded
      assert_equal ['A/cpu'], @target.media.map(&:digest)
    end
  end

  def test_media_prefix_clamps_at_the_first_differing_image
    m = ->(slot,digest,nx=2,ny=2) { Citron::Media.new(slot:slot,nx:nx,ny:ny,digest:digest) }
    clamp = Citron::PromptCache.method(:media_prefix)
    assert_equal 50, clamp.(50,[m.(5,'a'),m.(20,'b')],[m.(5,'a'),m.(20,'b')])
    assert_equal 20, clamp.(50,[m.(5,'a'),m.(20,'b')],[m.(5,'a'),m.(20,'c')])
    assert_equal 5, clamp.(50,[m.(5,'a'),m.(20,'b')],[m.(5,'z'),m.(20,'c')])
    assert_equal 20, clamp.(50,[m.(5,'a'),m.(20,'b')],[m.(5,'a')])
    assert_equal 20, clamp.(50,[m.(5,'a')],[m.(5,'a'),m.(20,'b')])
    assert_equal 5, clamp.(50,[m.(5,'a',2,2)],[m.(5,'a',4,1)])
    # Images at or after n do not matter; one straddling n does.
    assert_equal 20, clamp.(20,[m.(5,'a'),m.(20,'b')],[m.(5,'a'),m.(20,'c')])
    assert_equal 21, clamp.(21,[m.(5,'a'),m.(20,'b')],[m.(5,'a'),m.(20,'b')])
    assert_equal 20, clamp.(21,[m.(20,'b')],[m.(20,'c')])
  end
end
