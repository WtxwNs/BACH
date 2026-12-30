from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import mido

from bach.data import pack
from bach.material import synthetic_song
from bach.midi import write_midi
from bach.patches import WIDTH, EMPTY, join_pairs, pairs, serialize, EOA, SOA, EOD
from bach.prosody import schedule
from bach.score import TONICS, Song, score_abc, export_score, verify_abc


class Scores(unittest.TestCase):
    def test_concert_pitch(self):
        for case in range(12):
            song, _, bars = synthetic_song(82 + case)
            for minor in (False, True):
                spec = replace(song, tonic=TONICS[case], minor=minor)
                abc = score_abc(spec, bars)
                score = verify_abc(spec, bars, abc)
                self.assertEqual(score.voices["Vocal"].time, 4 * spec.length)
                self.assertGreater(len(score.voices["Vocal"].notes), 0)

    def test_bar_patches(self):
        count = 0
        for index in range(30):
            song, slots, bars = synthetic_song(index)
            for bar in bars:
                stream = pairs(bar)
                self.assertEqual(join_pairs(stream), bar.streams())
                for a, b in stream:
                    self.assertEqual(len(a), WIDTH)
                    self.assertEqual(len(b), WIDTH)
                    count += int(EMPTY in (a, b))
            trace = serialize(song, slots, bars, False)
            for tag in (SOA, EOA):
                self.assertEqual(sum(v[0] == tag for v, _ in trace.tokens), len(song.sections))
            self.assertEqual(trace.tokens[-1][0][0], EOD)
            self.assertEqual(len(pack(song, slots, bars, False)), len(trace.tokens))
        self.assertGreater(count, 50)

    def test_real_lyrics(self):
        songs = sorted(Path("songs").glob("*.json"))
        self.assertGreaterEqual(len(songs), 3)
        for file in songs:
            song = Song.load(file)
            slots, mapping = schedule(song)
            self.assertEqual(len(slots), song.length)
            self.assertTrue(all(s.count <= 8 for s in slots))
            self.assertEqual(sum(len(m["syllables"]) for m in mapping), sum(s.count for s in slots))
            self.assertGreater(len(mapping), 30)

    def test_midi(self):
        work = Path(".work/tests")
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as d:
            for i in range(12):
                song, slots, bars = synthetic_song(8402 + i)
                root = Path(d)
                export_score(root, replace(song, tonic=TONICS[i]), bars)
                seconds = write_midi(root)
                self.assertAlmostEqual(seconds, 240 * song.length / song.bpm, places=2)
                midi = mido.MidiFile(str(root / "backing.mid"))
                self.assertNotIn("voice", [track.name for track in midi.tracks])
                for track in midi.tracks:
                    active = set()
                    for msg in track:
                        if msg.type == "note_on":
                            self.assertNotIn(msg.note, active, (track.name, i, msg))
                            active.add(msg.note)
                        if msg.type == "note_off":
                            active.remove(msg.note)
                    self.assertFalse(active)


if __name__ == "__main__":
    unittest.main()
