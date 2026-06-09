import unittest

from src.bleu import corpus_bleu
from src.data import read_niutrans_paired
from src.vocab import Vocab


class BleuAndVocabTest(unittest.TestCase):
    def test_bleu_exact_match_is_high(self):
        refs = [["i", "like", "machine", "translation"]]
        hyps = [["i", "like", "machine", "translation"]]
        self.assertAlmostEqual(corpus_bleu(refs, hyps), 100.0, places=6)

    def test_vocab_roundtrip(self):
        vocab = Vocab.build([["我", "喜欢", "学习"], ["我", "喜欢", "翻译"]])
        ids = vocab.encode(["我", "喜欢", "学习"], add_bos=True)
        self.assertEqual(vocab.decode(ids), ["我", "喜欢", "学习"])
        self.assertIn(vocab.unk_id, vocab.encode(["不存在"], add_eos=False))

    def test_niutrans_paired_reader(self):
        examples = read_niutrans_paired("data/niutrans_sample/Dev-set/Niu.dev.txt")
        self.assertEqual(len(examples), 400)
        self.assertGreater(len(examples[0].src), 0)
        self.assertGreater(len(examples[0].tgt), 0)


if __name__ == "__main__":
    unittest.main()
