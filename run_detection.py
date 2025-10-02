# 1. Convert audio to spectrogram-in-jumps
# 2. Detect warblers in SIJs
# If detected:
#   3. Determine bounding box and translate it to sec-freq space
#   4. Save audio segment cropped around bounding box to audio_detections folder
#   5. Save annotated copy of SIJ to image_detections folder

from classes import Audio # ours
import os
from ultralytics import YOLO
from pathlib import Path

# Set current directory to find data
os.chdir(os.getcwd()) 

# Load model
model_run = 16 # Remember to update this number
model = YOLO(f"runs/detect/train{model_run}/weights/last.pt")

# Get input paths
base_audio_path = "raw_data/a_few_recordings/" # raw_data/formatted_recordings
audio_names = []
for filename in os.listdir(base_audio_path):
    if not filename.startswith('.'):
        file = Path(base_audio_path) / filename
        audio_names.append(file.name)

# Iterate through audio
for audio_name in audio_names:
    # Get audio path
    audio_path = base_audio_path+audio_name
    print(audio_path)

    # Process audio by detection
    for segment in Audio(
            audio_path,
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
        .segment_by_energy(
            hop_prop=0.3,
            max_overlap=0.25
        ):
        # segment.segment_in_jumps(hop_prop=0.3):
        segment.save_spectrogram(
            path_to_dir="energy_segments/"
        ) \
        .detect(
            model=model,
            audio_dir="detected_audio/",
            conf_level = 0.5,
            tmp_file="tmp_file_for_processing",
            add_rectangles="detected_spectrogram/"
        )


