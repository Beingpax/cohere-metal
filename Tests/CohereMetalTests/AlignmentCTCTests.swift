import Metal
import XCTest
@testable import CohereMetal

final class AlignmentCTCTests: XCTestCase {
    func testSplitScoresKeepBlankBetweenRepeatedLabels() {
        let scores: [Float] = [
            4, 0, 0,
            0, 0, 4,
            4, 0, 0,
            0, 4, 0,
        ]
        let path = scores.withUnsafeBufferPointer {
            WordTimes.forcedAlign($0, frames: 8, classes: 3, targets: [0, 0, 1], blank: 2, split: 2)
        }
        XCTAssertEqual(path, [0, 0, 2, 2, 0, 0, 1, 1])
    }

    func testSelectedLogitsMatchModelRowsAndBiases() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["COHERE_METAL_DIR"] != nil,
                          "Set COHERE_METAL_DIR to a Nano bundle with word timestamps")
        let gpu = try GPU()
        let model = try Model(device: gpu.device)
        try XCTSkipUnless(model.entries["align.ctc.w"] != nil, "Nano timestamp weights required")
        let heads = try AlignmentHeads(gpu: gpu, model: model)
        let width = model.config.encoder.dim, blank = heads.config.blank
        let source = model.buffer.contents()
        let weights = source.advanced(by: model.offset("align.ctc.w")).assumingMemoryBound(to: Float16.self)
        let biases = source.advanced(by: model.offset("align.ctc.b")).assumingMemoryBound(to: Float.self)

        // One-hot frames pick out individual weights. Cover both GEMM tiles and a partial final tile,
        // then a shorter transcript to catch stale columns from the previous call.
        for (frames, ids) in [(201, Array((0..<129).reversed()) + [blank]), (7, [blank - 1, 0, blank])] {
            let input = gpu.buffer(bytes: frames * width * 4)
            let x = input.contents().assumingMemoryBound(to: Float.self)
            x.initialize(repeating: 0, count: frames * width)
            for t in 0..<frames { x[t * width + (t * 17) % width] = 1 }
            let cb = try XCTUnwrap(gpu.queue.makeCommandBuffer())
            let pass = Pass(cb)
            heads.capture(pass, layer: heads.config.ctc_layer, x: input, rows: frames)
            try heads.encodeCTC(pass, classes: ids, T3: frames)
            pass.end()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }

            let logits = heads.logits.contents().assumingMemoryBound(to: Float.self)
            for t in 0..<frames {
                for (j, id) in ids.enumerated() {
                    let expected = Float(weights[id * width + (t * 17) % width]) + biases[id]
                    XCTAssertEqual(logits[t * ids.count + j], expected, accuracy: 0.0001)
                }
            }
        }
    }
}
