# src/notes_to_midi.py
import pickle
from music21 import instrument, note, stream, chord

INPUT_FILE = "data/notes.pkl"
OUTPUT_FILE = "data/output.mid"

def load_notes():
    with open(INPUT_FILE, "rb") as f:
        notes = pickle.load(f)
    print(f"Loaded {len(notes)} notes from {INPUT_FILE}")
    return notes

def notes_to_midi(notes, output_file=OUTPUT_FILE):
    """Convert a list of note strings back into a MIDI file."""
    offset = 0
    output_notes = []

    for item in notes:
        # If chord (e.g., "60.64.67")
        if "." in item or item.isdigit():
            chord_notes = []
            for n in item.split("."):
                cn = note.Note(int(n))
                cn.storedInstrument = instrument.Piano()
                chord_notes.append(cn)
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:  # Single note
            new_note = note.Note(item)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        # Increment offset to avoid overlap
        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=output_file)
    print(f"✅ MIDI file written to {output_file}")

def main():
    notes = load_notes()
    if not notes:
        print("⚠️ No notes found in notes.pkl")
        return
    notes_to_midi(notes)

if __name__ == "__main__":
    main()
