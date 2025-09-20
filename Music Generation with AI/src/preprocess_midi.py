# src/preprocess_midi.py
import os
import pickle
from music21 import converter, instrument, note, chord

midi_folder = "data/midi"
output_file = "data/notes.pkl"

def get_notes():
    """Extract notes and chords from all MIDI files in the data/midi folder."""
    notes = []

    for file in os.listdir(midi_folder):
        if file.endswith(".mid") or file.endswith(".midi"):
            file_path = os.path.join(midi_folder, file)
            print(f"Parsing {file_path}")

            midi = converter.parse(file_path)

            # Try to separate by instrument
            parts = instrument.partitionByInstrument(midi)
            if parts:  # If multiple instruments, parse them all
                notes_to_parse = []
                for part in parts.parts:
                    notes_to_parse.extend(part.recurse())
            else:  # If flat structure
                notes_to_parse = midi.flat.notes

            # Extract notes and chords
            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))

    return notes

def save_notes(notes):
    """Save notes to a pickle file."""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "wb") as f:
        pickle.dump(notes, f)
    print(f"Saved {len(notes)} notes to {output_file}")

def main():
    if not os.path.exists(midi_folder):
        raise RuntimeError(f"MIDI folder {midi_folder} not found.")

    notes = get_notes()
    if not notes:
        print("⚠️ No notes were extracted. Check if your MIDI files contain melody/chords.")
    save_notes(notes)

if __name__ == "__main__":
    main()
