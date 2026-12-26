import tempfile
import unittest
from pathlib import Path

from sentencepiece import sentencepiece_model_pb2

from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _write_model(path: Path) -> dict[str, int]:
    sp = sentencepiece_model_pb2.ModelProto.SentencePiece
    entries = (
        ("<unk>", sp.UNKNOWN),
        ("<s>", sp.CONTROL),
        ("</s>", sp.CONTROL),
        ("<pad>", sp.CONTROL),
        ("alpha", sp.NORMAL),
        ("beta", sp.NORMAL),
    )
    model = sentencepiece_model_pb2.ModelProto()
    model.trainer_spec.vocab_size = len(entries)
    model.trainer_spec.unk_id = 0
    model.trainer_spec.bos_id = 1
    model.trainer_spec.eos_id = 2
    model.trainer_spec.pad_id = 3
    for piece, piece_type in entries:
        model.pieces.add(piece=piece, type=piece_type)
    path.write_bytes(model.SerializeToString())
    return {piece: i for i, (piece, _) in enumerate(entries)}


class TestErgoTokenizer(unittest.TestCase):
    def test_get_vocab_caches_plain_dict(self):
        """get_vocab() returns and reuses a plain dict matching the SP vocab."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "tokenizer.model"
            expected = _write_model(model_path)
            tokenizer = ErgoTokenizer(str(model_path))

            v1 = tokenizer.get_vocab()
            self.assertIsInstance(v1, dict)
            self.assertEqual(v1, expected)
            self.assertIs(tokenizer.get_vocab(), v1)


if __name__ == "__main__":
    unittest.main()
