from pathlib import Path
import unittest

import numpy as np

from bach.data import NC, NT, pack
from bach.joint import Allowed, as_bar, DONE
from bach.material import synthetic_song
from bach.open_data import remove_length
from bach.patches import EMPTY, EOA, pairs, serialize
from bach.prosody import connected, divide, schedule
from bach.score import Bar, CHORDS, Song


class Joint(unittest.TestCase):
    def test_lengths(self):
        for index in range(12):
            song, slots, bars = synthetic_song(index + 1203)
            for condition in (True, False):
                data = remove_length(pack(song, slots, bars, condition))
                seq, ctrl, target = serialize(song, slots, bars, condition, open_form=True).arrays()
                np.testing.assert_array_equal(data[:, :NT], seq.reshape(len(seq), -1))
                np.testing.assert_array_equal(data[:, NT:NT + NC], ctrl)
                np.testing.assert_array_equal(data[:, NT + NC], target)
                self.assertTrue(np.all(ctrl[target > 0, 6] == 0))
                self.assertEqual(int((seq[:, 0, 0] == EOA).sum()), len(song.sections))

    def test_events(self):
        grammar = Allowed()
        bars = [
            Bar(vocal, instrument, chord)
            for chord in range(len(CHORDS))
            for vocal in ((), ((0, 60, 16),), ((2, 67, 6), (10, 64, 6)),
                          tuple((2 * i, 60, 1) for i in range(8)))
            for instrument in ((), ((0, 69, 12), (12, 71, 4)),
                               tuple((2 * i, 65, 1) for i in range(8)))
        ]
        with_noop = 0
        for bar in bars:
            states = [grammar.voice[len(bar.vocal)], grammar.ins[0]]
            events = [[], []]
            for pair in pairs(bar):
                for k, stream in enumerate(pair):
                    if stream == EMPTY:
                        with_noop += 1
                        self.assertEqual(states[k], DONE)
                        states[k] = grammar.empty
                    for byte in stream:
                        value = int(grammar.actions[states[k], byte])
                        states[k] = int(grammar.targets[states[k], byte])
                        self.assertGreaterEqual(states[k], 0, (bar, stream, byte))
                        events[k].append(value)
            self.assertEqual(states, [DONE, DONE])
            self.assertEqual(as_bar(events), bar)
        self.assertGreater(with_noop, 0)

    def test_phrasing(self):
        self.assertEqual(divide("Yes", 2, True), ((), (("Yes", 0, 1),)))
        self.assertEqual(divide("好", 2, True), ((), (("好", 0, 1),)))
        self.assertEqual(connected("Riding home"), {1})
        self.assertIn(2, connected("我回家了"))
        song = Song.load(Path("songs/rooftop.json"))
        slots, rows = schedule(song)
        self.assertEqual(len(slots), song.length)
        self.assertEqual(sum(x.count for x in slots), sum(len(x["syllables"]) for x in rows))


if __name__ == "__main__":
    unittest.main()
