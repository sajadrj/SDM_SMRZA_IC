# Image captioning in English and Persian

A software development management project by the SMRZA group. Given a photo, the system generates an English caption, translates it into Persian and reads the English caption aloud.

## How it works

1. A convolutional neural network extracts visual features from the photo.
2. An LSTM decodes those features into an English sentence.
3. The script translates the caption into Persian using `google_trans_new` and generates English audio with gTTS.

The TensorFlow/Keras implementation follows the approach of *Show and Tell* (Vinyals et al., 2015).

## Try a photo

1. Download the [trained model and tokenizer](https://drive.google.com/drive/folders/13XBxlsHVWwp3VNxoI7gCQL-xuDXmUFtU?usp=sharing) provided by the project team.
2. Open [final_version.py](final_version.py) in an IPython environment with TensorFlow and Keras. The lines beginning with `!` are notebook shell commands. For standard Python, run those commands separately in a terminal without the prefix at the corresponding steps.
3. Replace the Windows paths for the tokenizer, model, input photo, text file and MP3 with local paths. Use the same text file in the Python and gTTS commands.
4. Run the steps in order. Check the printed English and Persian captions, then play `ForVoice.mp3`.

Translation and speech synthesis use online services. The original code dates from 2021, so package compatibility and service availability may vary.
