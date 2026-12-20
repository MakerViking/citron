require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/weights'

class PrefetchAsyncTest < Minitest::Test
  F32 = 0
  COLS = 1024
  ROWS = 64

  def with_mapping
    Tempfile.create('rows') do |file|
      file.write("\0".b*(COLS*4*ROWS))
      file.flush
      yield Citron::Weights.map_weights(file.fileno,COLS*4*ROWS)
    end
  end

  def request(mapping) = Citron::Weights.prefetch_rows_async(mapping,F32,COLS,ROWS,[1,7,33].pack('L*'),3)

  # A forked child has no worker thread; it must not wait for the parent's.
  def test_fork_child_starts_its_own_worker
    with_mapping do |mapping|
      assert_equal 0, request(mapping)
      pid = fork do
        request(mapping)
        Citron::Weights.prefetch_wait
        Citron::Weights.unmap_weights(mapping)
        exit!(0)
      end
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC)+10
      status = nil
      until (status = Process.wait2(pid,Process::WNOHANG)&.last) || Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        sleep 0.01
      end
      unless status
        Process.kill(:KILL,pid)
        Process.wait(pid)
      end
      assert status&.success?, 'the forked child hung or failed'
      Citron::Weights.prefetch_wait
      Citron::Weights.unmap_weights(mapping)
    end
  end

  # Unmapping, also from the GC, waits for a pending request into the mapping.
  def test_unmap_after_request
    with_mapping do |mapping|
      20.times { request(mapping) }
      Citron::Weights.unmap_weights(mapping)
    end
    with_mapping { |mapping| request(mapping) }
    GC.start
    Citron::Weights.prefetch_wait
  end
end
