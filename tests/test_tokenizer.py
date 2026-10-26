import unittest

from tokenizer import build_vocabulary, decode, encode

class TestBuildVocabulary(unittest.TestCase):
    def test_builds_sorted_vocabulary_with_unknown_token(self):
        token_to_id, id_to_token = build_vocabulary("banana!")

        self.assertEqual(
            token_to_id,
            {"!": 0, "a": 1, "b": 2, "n": 3, "<UNK>": 4},
        )
        self.assertEqual(
            id_to_token,
            {0: "!", 1: "a", 2: "b", 3: "n", 4: "<UNK>"},
        )


class TestEncode(unittest.TestCase):
    def test_encodes_known_characters(self):
        token_to_id, _ = build_vocabulary("banana!")

        self.assertEqual(
            encode("banana!", token_to_id),
            [2, 1, 3, 1, 3, 1, 0],
        )

    def test_uses_unknown_token_for_unseen_characters(self):
        token_to_id, _ = build_vocabulary("banana!")

        self.assertEqual(
            encode("ba?", token_to_id),
            [2, 1, 4],
        )

class TestDecode(unittest.TestCase):
    def test_decodes_known_token_ids(self):
        _, id_to_token = build_vocabulary("banana!")

        self.assertEqual(
            decode([2, 1, 3, 1, 3, 1, 0], id_to_token),
            "banana!",
        )

    def test_decodes_unknown_token(self):
        _, id_to_token = build_vocabulary("banana!")

        self.assertEqual(
            decode([2, 1, 4], id_to_token),
            "ba<UNK>",
        )