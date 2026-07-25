import unittest
from unittest.mock import patch

from kokoro_tts import chunk_text_by_phonemes, create_audio_at_target_wpm, main


def mock_kokoro():
    kokoro = unittest.mock.Mock()
    kokoro.tokenizer.phonemize.side_effect = lambda text, lang: text.replace(" ", "")
    return kokoro


class PhonemeChunkTests(unittest.TestCase):
    def test_groups_complete_sentences_under_phoneme_limit(self):
        kokoro = mock_kokoro()
        text = "One short sentence. Another complete sentence! Final words."

        chunks = chunk_text_by_phonemes(text, kokoro, "en-us", max_phonemes=35)

        self.assertEqual(" ".join(chunks), text)
        self.assertTrue(all(len(c.replace(" ", "")) <= 35 for c in chunks))
        self.assertFalse(any(c.endswith("Another complete") for c in chunks))


class TwoPassSpeedTests(unittest.TestCase):
    def test_regenerates_with_corrected_native_model_speed(self):
        kokoro = mock_kokoro()
        kokoro.create.side_effect = [([0] * 24_000, 24_000), ([0] * 48_000, 24_000)]

        samples, sample_rate, corrected_speed = create_audio_at_target_wpm(
            kokoro, "one two three four", "voice", 1.0, "en-us", 120
        )

        self.assertEqual(len(samples), 48_000)
        self.assertEqual(sample_rate, 24_000)
        self.assertEqual(kokoro.create.call_count, 2)
        # The smoothed correction is capped to an 8% change from the preceding
        # group's model speed.
        self.assertAlmostEqual(corrected_speed, 0.92)
        self.assertAlmostEqual(kokoro.create.call_args_list[1].kwargs["speed"], 0.92)

    def test_skips_second_pass_when_already_within_one_percent(self):
        kokoro = mock_kokoro()
        kokoro.create.return_value = ([0] * 48_000, 24_000)

        create_audio_at_target_wpm(
            kokoro, "one two three four", "voice", 1.0, "en-us", 120
        )

        self.assertEqual(kokoro.create.call_count, 1)


class CliTests(unittest.TestCase):
    def test_rejects_target_wpm_outside_range(self):
        with patch("sys.argv", ["kokoro-tts", "input.txt", "--target-wpm", "20"]):
            with self.assertRaises(SystemExit):
                main()

    def test_rejects_target_wpm_while_streaming(self):
        with (
            patch("sys.argv", ["kokoro-tts", "-", "--stream", "--target-wpm", "200"]),
            self.assertRaises(SystemExit),
        ):
            main()

    def test_rejects_target_wpm_for_non_whitespace_language(self):
        with (
            patch("sys.argv", ["kokoro-tts", "-", "--lang", "cmn", "--target-wpm", "200"]),
            self.assertRaises(SystemExit),
        ):
            main()


if __name__ == "__main__":
    unittest.main()
