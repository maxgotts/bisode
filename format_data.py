## The purpose is to generate training data (images + labels) from paired audio and selection table

from classes import * # ours
import os

os.chdir(os.getcwd()) # Set current directory to find data

# Get paths
base_audio_path = "raw_data/formatted_recordings/"
base_selectiontable_path = "raw_data/selections/"
names = []
for filename in os.listdir(base_selectiontable_path):
    if not filename.startswith('.'):
        file = Path(base_selectiontable_path) / filename
        names.append(file.name.replace(".Table.1.selections.txt",""))

audio_names = [f"{name}.wav" for name in names]
selectiontable_names = [f"{name}.Table.1.selections.txt" for name in names]

# Process audio by path
for i in range(len(audio_names)):
    # Get audio path
    audio_path = base_audio_path+audio_names[i]
    print(audio_path)

    # Get selection table path
    selectiontable_path = base_selectiontable_path+selectiontable_names[i]
    print(selectiontable_path)

    # Process audio from table
    Audio(audio_path,
                   low=1000, # Hz
                   high=22000 # Hz
        ) \
        .__processor__(
            width=640, # px
            height=640, # px
            segment_length=3, # s
            fft_pars={
                "window": "hann",
                "n_fft": 2048,
                "win_length": 2048,
                "hop_length": 2048 // 4
            }
        ) \
        .add_selectiontable(selectiontable_path) \
        .process_from_table(
            images_dir="train/images/",
            labels_dir="train/labels/"
        )