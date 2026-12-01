# Auditory-EEG

Experiments on decoding natural music from EEG using auditory encoders and CLAP.

- [Audio window localization](results/music_caption_pilot/NMEDT_AUDIO_WINDOW_EXPERT.md)
- [Aligned eight-second MUSIN-G test](results/music_caption_pilot/MUSIN_8S_ALIGNED_WINDOWS.md)
- [Five-second song identification](results/music_caption_pilot/NMEDT_5S_SONG_IDENTIFICATION.md)
- [Caption expert and recognition audit](results/music_caption_pilot/nmedt_private_caption/REPORT.md)
- [Window-level text generation](results/music_caption_pilot/nmedt_window_bart_final/REPORT.md)

The experiment reports give the model, dataset and cache requirements. Model weights, recordings, per-listener outputs, and unprocessed data are stored separately. Scripts used in these experiments are under code/auditory_encoder.

Cache preparation uses the local LP-MusicCaps implementation in `code/information/lpmc_model` and the associated model files in the data root. The upstream source is described in the [LP-MusicCaps repository](https://github.com/seungheondoh/lp-music-caps).
