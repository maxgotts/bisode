### This is the classes page for the package YeWaDe (Yellow Warbler Detector)

import os.path
import numpy as np
import pandas as pd
import librosa as lb
import matplotlib.pyplot as plt
from pydub import AudioSegment as AS
import pydub.scipy_effects
import matplotlib.patches as patches
from pathlib import Path
import shutil
import scipy as sp
# from birdnetlib import RecordingFileObject
# from birdnetlib.analyzer import Analyzer

# analyzer = Analyzer() # BirdNET Analyzer
dpi = 192
yewa_label = 0

class Audio:
    def __init__(self, audio_path, low, high):
        # Store and comprehend path
        self.path = audio_path # Full path (e.g. to read file)
        path_obj = Path(self.path)
        self.path_to_dir = path_obj.parent.absolute() # Path to the parent directory
        self.name_ext = path_obj.name # Name of the file (with extension)
        self.name = path_obj.stem # Name of the file (no extension)

        # Load signal and attributes
        self.signal = None 
        self.load()
        self.low = low
        self.high = high
        # self.bandpass()

        # Set processor variables
        self.width = None
        self.height = None
        self.segment_length = None
        self.fft_pars = {} # Set to {} so that fft_pars = None in save_spectrogram defaults to self.fft_pars

        # Initialize selection table
        self.selectiontable = None

        self.segments = [] # Children of the primary audio
    
    def load(self):
        self.signal = AS.from_file(self.path).set_channels(1) # Load file and mix to mono
        return self

    def freq_range(self):
        return [self.low, self.high]
    
    def duration(self):
        return self.signal.duration_seconds
    
    def sr(self):
        return self.signal.frame_rate
    
    def bandpass(self, low=None, high=None, order=3):
        if low is not None: self.low = low
        if high is not None: self.high = high
        self.signal = self.signal.high_pass_filter(self.low,order=order).low_pass_filter(self.high,order=order)
        return self
    
    def to_librosa(self):
        return np.array(self.signal.get_array_of_samples()).astype(np.float32)

    def save_spectrogram(self, width=None, height=None, path_to_dir=None, fft_pars=None, add_rectangles=False, name=None):
        if width is None:
            width = self.width
        if width is None:
            width = 640
        if height is None:
            height = self.height
        if height is None:
            height = 640
        
        if path_to_dir is None:
            path_to_dir = self.path_to_dir
        if name is None:
            path = Path(path_to_dir) / f"{self.name}.jpg"
        else:
            path = Path(path_to_dir) / f"{name}.jpg"

        # Get FFT pars
        if fft_pars is None:
            fft_pars = self.fft_pars
        DEFAULT = {
            "window": "hann",
            "n_fft": 2048,
            "win_length": fft_pars.get("n_fft",2048),
            "hop_length": fft_pars.get("win_length",2048) // 4
        }
        window = fft_pars.get("window",DEFAULT["window"])
        n_fft = fft_pars.get("n_fft",DEFAULT["n_fft"])
        hop_length = fft_pars.get("hop_length",DEFAULT["hop_length"])
        win_length = fft_pars.get("win_length",DEFAULT["win_length"])

        # Set-up figure
        fig, ax = plt.subplots(figsize=(1.3*height/dpi, 1.293*width/dpi), dpi=dpi)  # Set the background color to black
        
        # Get frequencies within low - high range
        frequencies = lb.fft_frequencies(sr=self.sr())
        idx = np.where(np.logical_and(frequencies>=self.low, frequencies<=self.high))[0]

        # Convert AS signal to lb format
        converted_signal = self.to_librosa()
        
        # Generate spectrogram
        spectrogram = lb.stft(converted_signal, n_fft=n_fft, window=window, hop_length=hop_length, win_length=win_length) # Do the FFT step
        filtered_spectrogram = spectrogram[idx, :] # filter for the specific range of frequencies
        D = lb.amplitude_to_db(np.abs(filtered_spectrogram), ref=np.max) # Generate spectrogram
        lb.display.specshow(D, sr=self.sr(), x_axis="time", fmin=self.low, fmax=self.high, ax=ax, n_fft=n_fft, hop_length=hop_length, win_length=win_length, y_coords=frequencies[idx])  # Specify frequency range

        # Add rectangles
        if add_rectangles:
            for _, _, start_time, end_time, low, high in self.selectiontable.get_rows():
                rect = patches.Rectangle((start_time, low), end_time-start_time, high-low, linewidth=1, edgecolor='w', facecolor='none')
                ax.add_patch(rect)
        # if type(add_rectangles)==pd.DataFrame:
        #     for _, _, start_time, end_time, low, high in add_rectangles.to_numpy():
        #         rect = patches.Rectangle((start_time, low), end_time-start_time, high-low, linewidth=1, edgecolor='w', facecolor='none')
        #         ax.add_patch(rect)
        
        # Remove axes
        ax.axis('off')
        
        # Save and close figure
        fig.savefig(path, bbox_inches='tight', pad_inches=0, transparent=True) # Save figure
        plt.close(fig) # Close figure

        return self

    def save_audio(self, path_to_dir, format="wav"):
        if path_to_dir is None:
            path_to_dir = self.path_to_dir
        path = Path(path_to_dir) / f"{self.name}.{format}"
        self.signal.export(path, format=format)
        return self

    def segment(self, start_sec, end_sec, ID=None):
        # TODO: clip start_sec to 0 and end_sec to full-length

        if start_sec == 0 and end_sec == self.duration(): # No changes to make
            return self

        if ID is None: # This is the ID of the child segment
            ID = len(self.segments) # Just make it number of children + 1 - 1

        segment = AudioSegment(self, start_sec, end_sec, ID) # Create segment
        self.segments.append(segment) # Add segment to children
        
        return segment # Return new segment
    
    def translate_sec_to_frac(self, sec):
        ''' sec is a set of second numbers '''
        return np.array(sec)/self.duration()
    
    def translate_hz_to_frac(self, hz):
        ''' hz is a set of frequency numbers '''
        return (np.array(hz)-self.low)/(self.high-self.low)
    
    def translate_frac_to_sec(self, frac):
        ''' frac is a set of time fractions '''
        return np.array(frac)*self.duration()
    
    def translate_frac_to_hz(self, frac):
        ''' frac is a set of frequency fractons '''
        return np.array(frac)*(self.high-self.low)+self.low
    
    def add_selectiontable(self, selectiontable_path="", selectiontable=None):
        if selectiontable is not None:
            self.selectiontable = selectiontable
            self.selectiontable.replace_audio(self)
        else:
            self.selectiontable = SelectionTable(selectiontable_path, self)
        return self

    def add_selectiontable_df(self, df, from_raven=True):
        self.selectiontable = SelectionTable(audio=self, selectiontable=df, from_raven=from_raven)
        return self
    
    def get_selectiontable(self):
        return self.selectiontable
    
    def has_selectiontable(self):
        return self.selectiontable is not None
    
    def shift_selectiontable(self, amount_sec):
        if self.has_selectiontable():
            self.selectiontable.shift(amount_sec)
    
    def copy_selectiontable(self, new_audio=None):
        if self.has_selectiontable():
            return self.selectiontable.make_copy(new_audio)
        else:
            return self.selectiontable
    
    def shift_selectiontable(self, amount):
        if self.has_selectiontable():
            return self.selectiontable.shift(amount)
        else:
            return self.selectiontable
    
    def filter_selectiontable(self, start, end):
        if self.has_selectiontable():
            return self.selectiontable.filter(start, end)
        else:
            return self.selectiontable
    
    def has_species(self, species, conf_level): 
        # Uses BirdNET to determine if the signal contains a species observation with 
        # a minimum confidence level
    #     recording = RecordingFileObject(
    #         analyzer,
    #         self.signal,
    #         min_conf=conf_level
    #     )
    #     recording.analyze()
    #     return len(list(
    #             filter(
    #                 lambda x: x["confidence"] > conf_level and x["scientific_name"] == species,
    #                 recording.detections
    #             )
    #         )
    #     ) > 0  
        return self

    def __processor__(self, width, height, segment_length, fft_pars={}):
        # Set audio processing values for the Audio object
        self.width = width
        self.height = height
        self.segment_length = segment_length
        DEFAULT = {
            "window": "hann",
            "n_fft": 2048,
            "win_length": fft_pars.get("n_fft",2048),
            "hop_length": fft_pars.get("win_length",2048) // 4
        }
        self.fft_pars = {
            "window": fft_pars.get("window",DEFAULT["window"]),
            "n_fft": fft_pars.get("n_fft",DEFAULT["n_fft"]),
            "win_length": fft_pars.get("win_length",DEFAULT["win_length"]),
            "hop_length": fft_pars.get("hop_length",DEFAULT["hop_length"])
        }

        return self
    
    def process_from_table(self, images_dir, labels_dir, padding=1.0, save_audio=False):
        if not self.has_selectiontable():
            raise ValueError("Selection table not provided")
        for _, _, start_time, _, _, _ in self.selectiontable.get_rows():
            if padding=="random":
                padding_value = 1 # s; TODO: make this a random amount
            elif type(padding)==float or type(padding)==int:
                padding_value = padding
            segment_start = max(start_time-padding_value,0) # s; Start random_panding sec before the song begins 
            segment_end = segment_start + self.segment_length # s; End after segment_length sec
            segment = self.segment(segment_start, segment_end) \
                .save_spectrogram(self.width, self.height, path_to_dir = images_dir, fft_pars=self.fft_pars)
            if save_audio!=False:
                segment.save_audio(save_audio)
            segment.get_selectiontable() \
                .save_yolo(path_to_dir = labels_dir)

    def segment_in_jumps(self, hop_prop=0.5):
        # Determine hop_length from hop_proportion
        hop_length = self.segment_length * hop_prop

        # Ininitialize segments list
        segments = []

        # Iterate through segments
        START = 0
        END = self.segment_length
        duration = self.duration()
        while END <= duration:
            # Increment to the next segment
            START = START + hop_length
            END = END + hop_length

            # Create segment and add it to the array
            segment = self.segment(START, END)
            segments.append(segment)
        
        return segments
    
    def segment_by_energy(self, hop_prop=0.5, max_overlap=0.25):
        # Center length window in the middle of the energy peak

        # Set parameters
        frame_length=self.fft_pars["win_length"]
        hop_length=round(self.fft_pars["win_length"] * hop_prop)
        if float(hop_length) != self.fft_pars["win_length"] * hop_prop:
            print(f"Warning: rounded hop_length, so hop_prop is now {hop_length/self.fft_pars["win_length"]}, not {hop_prop}")
        max_overlap_s = max_overlap * self.segment_length

        # Do root-mean-square energy
        signal_lb = self.to_librosa()
        rms = lb.feature.rms(y=signal_lb, frame_length=frame_length, hop_length=hop_length)[0]
        t_rms = lb.frames_to_time(range(len(rms)), sr=self.sr(), hop_length=hop_length)
        sq_rms = rms**2

        # Determine peaks
        rms_peaks = np.array(sp.signal.find_peaks(sq_rms, prominence=max(sq_rms)/4)[0])
        t_peaks = t_rms[rms_peaks]
        print(t_peaks)

        # Iteratively generate segment lengths
        segment_times = []
        for t in t_peaks:
            start = t-self.segment_length/2
            end = t+self.segment_length/2
            if start < 0 or end > self.duration():
                start = max(0, start)
                end = min(self.duration(), end)
                print(f"Warning: duration will {end-start} s, not exactly {self.segment_length} s")
            segment_times.append([start, t, end])
            # print("First:",start,t,end)
        
        # Collect together sets with high overlap
        merges = []
        current_merge = []
        previous_t = None
        previous_end = None
        for start, t, end in segment_times:
            if previous_end is not None:
                if previous_end - start < max_overlap_s:
                    # If no overlap, then add the current set
                    if current_merge != []: merges.append(current_merge)
                    current_merge = []
                    # print(f"Second: the overlap ({round(start,2)} - {round(previous_end,2)}) is less than {max_overlap_s}")
                else:
                    # If overlap, ...
                    # print(f"Second: the overlap ({round(start,2)} - {round(previous_end,2)}) is greater than {max_overlap_s}")
                    if current_merge == []: # If first overlap, add previous t
                        current_merge.append(previous_t)
                    # ... add current t
                    current_merge.append(t)
            
            # Update previous_*
            previous_t = t
            previous_end = end
        
        if current_merge != []: # Final merge
            merges.append(current_merge)

        # Merge together by taking average of the ts
        ts = []
        for merge in merges:
            print(merge, np.mean(merge))
            ts.append(np.mean(merge))
        
        # Iteratively generate segments lengths
        segments = []
        for t in ts:
            print("t is",t,"self.segment_length is",self.segment_length)
            start = t-self.segment_length/2
            end = t+self.segment_length/2
            if start < 0 or end > self.duration():
                start = max(0, start)
                end = min(self.duration(), end)
                print(f"Warning: duration will be {end-start} s, not exactly {self.segment_length} s")
            # print("Start:",start,"End:",end)
            print("Start",start,"End",end,"Duration",self.duration())
            segments.append(self.segment(start, end))
        
        return segments

    def detect(self, model, audio_dir, conf_level = 0.85, tmp_file="tmp_file_for_processing", add_rectangles=False):
        if self.duration() > self.segment_length:
            raise ValueError("Trying to 'detect' on a segment longer than self.length. First segment, then run detect.")

        # Save segment
        self.save_spectrogram(
            self.width,
            self.height,
            path_to_dir = ".",
            name=tmp_file, 
            fft_pars=self.fft_pars
        )

        # Detect on new file
        result = model(f"{tmp_file}.jpg")[0]
        boxes = result.boxes.xyxyn
        confidence = result.boxes.conf

        # If no boxes, skip
        if len(boxes)==0:
            print(f"Skipping because no boxes")
            return None

        # Initialize bounding box borders
        start_frac = -1
        end_frac = -1
        low_frac = -1
        high_frac = -1
        max_conf_level = -1

        # Find highest-confidence box
        for box_id, box in enumerate(boxes):
            # If confidence is smaller than conf_level or
            # is less than the highest confidence level thus far, skip
            if confidence[box_id] < max(max_conf_level, conf_level):
                continue
            
            # Update highest confidence
            max_conf_level = confidence[box_id]

            # Swap out boxes for highest-confidence boxes
            start_frac = box[0]
            end_frac = box[1]
            low_frac = box[2]
            high_frac = box[3]

        # Translate boxes to time-frequency
        start = self.translate_frac_to_sec(start_frac)
        end = self.translate_frac_to_sec(end_frac)
        low = self.translate_frac_to_hz(1-np.array(low_frac))
        high = self.translate_frac_to_hz(1-np.array(high_frac))

        # Save audio segment
        print("New segment, start:",start,"end:",end,"low:",low,"high:",high)
        self.segment(start, end) \
            .save_audio(audio_dir)
            #   .bandpass(low, high) # Skip for now, since box heights are not reliable
        
        # Create spectrogram with annotations (if desired)
        if add_rectangles!=False:
            self.add_selectiontable(
                    selectiontable=SelectionTable(
                        path=None,
                        audio=None,
                        selectiontable=pd.DataFrame(data={
                            "row":[0],
                            "label":[0],
                            "start":[start],
                            "end":[end],
                            "low":[low],
                            "high":[high]
                        })
                    )
                ) \
                .save_spectrogram(
                    width=self.width,
                    height=self.height,
                    path_to_dir=add_rectangles,
                    fft_pars=self.fft_pars,
                    add_rectangles=True
                )

        # Delete file to leave no trace
        Path.unlink(f"{tmp_file}.jpg")
    
        return self

    def process_by_detection(self):
        pass

class AudioSegment(Audio):
    def __init__(self, parent, start_sec, end_sec, ID):
        print(f"Creating segment number {ID}")

        # Set variables in relation to parent
        self.parent = parent
        self.ID = ID
        
        # Store timing relative to parent
        self.start_sec_in_parent = start_sec # within parent
        self.end_sec_in_parent = end_sec # within parent

        # Inherit parent values
        self.low, self.high = self.parent.freq_range()
        self.path_to_dir = self.parent.path_to_dir # The directory where the parent file lives
        self.name = self.parent.name+f"_{self.ID}" # This is the name without the extension, with the ID thrown in
        self.width = self.parent.width
        self.height = self.parent.height
        self.segment_length = self.parent.segment_length
        self.fft_pars = self.parent.fft_pars

        # Initialize non-inherited parent values
        self.segments = []

        # Inherit and trim audio signal
        self.signal = self.parent.signal[(self.start_sec_in_parent*1000):(self.end_sec_in_parent*1000)]
        
        # Make new selection table
        self.selectiontable = self.parent.copy_selectiontable(self)
        self.filter_selectiontable(start=self.start_sec_in_parent,end=self.end_sec_in_parent)
        self.shift_selectiontable(-self.start_sec_in_parent)
        
    def get_parent(self):
        return self.parent
    
    def get_ID(self):
        return self.ID

class SelectionTable:
    def __init__(self, path, audio, selectiontable = None, sep="\t", from_raven=True):
        self.path = path
        self.sep = sep
        self.audio = audio

        self.table = selectiontable
        if self.table is None:
            self.load(from_raven)

    def load(self, from_raven):
        self.table = pd.read_csv(self.path, sep=self.sep)
        if from_raven:
            self.table.rename(columns={"Begin Time (s)":"start","End Time (s)":"end","Low Freq (Hz)":"low","High Freq (Hz)":"high"}, inplace=True)
            self.table["row"] = [i for i in range(len(self.table))]
            self.table["label"] = yewa_label
            self.table = self.table[["row","label","start","end","low","high"]]
        return self

    def make_copy(self, new_audio=None):
        if new_audio is None:
            new_audio = self.audio
        return SelectionTable(path = self.path, audio = new_audio, selectiontable = self.table.copy(deep=True))

    def get_rows(self):
        return self.table.to_numpy()

    def save_yolo(self, path_to_dir=None, sep=" "):
        if path_to_dir is None:
            path_to_dir = self.audio.path_to_dir
        path = Path(path_to_dir) / f"{self.audio.name}.txt"

        start_frac = self.audio.translate_sec_to_frac(self.table["start"])
        end_frac = self.audio.translate_sec_to_frac(self.table["end"])
        low_frac = self.audio.translate_hz_to_frac(self.table["low"])
        high_frac = self.audio.translate_hz_to_frac(self.table["high"])

        label = self.table["label"]
        sec_center = (start_frac + end_frac)/2
        sec_width = end_frac - start_frac
        freq_center = (low_frac + high_frac)/2
        freq_width = high_frac - low_frac

        pd.DataFrame({
            "label":label,
            "sec_center":sec_center,
            "freq_center":1-freq_center,
            "sec_width":sec_width,
            "freq_width":freq_width
        }).to_csv(path, sep=sep, index=False, header=False)

        return self
    
    def save(self, path = None, sep=" "):
        self.table.to_csv(path, sep=sep, index=False)

    def shift(self, amount):
        ''' Increase the times in the selection table forward by amount '''
        if self.table is None:
            pass
        elif self.table is not None:
            self.table["start"] = self.table["start"] + amount
            self.table["end"] = self.table["end"] + amount
        return self
    
    def filter(self, start, end):
        self.table = self.table[ np.logical_and(self.table["start"] >= start, self.table["end"] <= end) ]
        
        return self
    
    def replace_audio(self, audio):
        self.audio = audio

        return self
    