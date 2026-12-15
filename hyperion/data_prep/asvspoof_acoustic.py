"""Acoustic-system labels for published ASVspoof and VCC attacks.

Labels describe the conversion or synthesis model, not the waveform generator.
They identify a named system where possible and otherwise describe the model
family. Attack IDs remain the more specific identifiers of individual systems.

Sources:
    https://www.asvspoof.org/papers/IEEE_J_STSP_ASVspoof.pdf
    https://arxiv.org/html/1911.01601
    https://www.isca-archive.org/odyssey_2018/lorenzotrueba18_odyssey.pdf
    https://www.isca-archive.org/vccbc_2020/yi20_vccbc.pdf
    https://datashare.ed.ac.uk/handle/10283/3061
    https://stopnienaukowe.archiwum.agh.edu.pl/fileadmin/default/templates/images/BIP%20-%20stopnie%20naukowe/habilitacje/2020/galka/Jakub_Galka_autoreferat.pdf
"""

# S3/S4 and S6/S7 differ in adaptation or features, not model family.
_ASVSPOOF2015 = {
    "S1": "frame_selection_VC",
    "S2": "spectral_slope_shift_VC",
    "S3": "HTS",
    "S4": "HTS",
    "S5": "joint_density_GMM_VC",
    "S6": "joint_density_GMM_VC",
    "S7": "joint_density_GMM_VC",
    "S8": "tensor_based_VC",
    "S9": "KPLS_VC",
    "S10": "MaryTTS",
}

# A12's LSTM predicts duration and F0 for a direct WaveNet system; it is not
# claimed to produce a spectrogram. A13's label describes the VC stage.
# A14/A15 use ASR bottleneck features; related VCC systems use posteriors.
# ASR_feature_LSTM_VC groups their similar LSTM conversion architectures.
_ASVSPOOF2019 = {
    "A01": "SAR_VAE_TTS",
    "A02": "SAR_VAE_TTS",
    "A03": "Merlin",
    "A04": "MaryTTS",
    "A05": "VAE_VC",
    "A06": "GMM_UBM_VC",
    "A07": "LSTM_TTS",
    "A08": "SAR_TTS",
    "A09": "LSTM_TTS",
    "A10": "Tacotron2",
    "A11": "Tacotron2",
    "A12": "LSTM_duration_F0",
    "A13": "moment_matching_VC",
    "A14": "ASR_feature_LSTM_VC",
    "A15": "ASR_feature_LSTM_VC",
    "A16": "MaryTTS",
    "A17": "VAE_VC",
    "A18": "i_vector_PLDA_VC",
    "A19": "GMM_UBM_VC",
}

# VCC 2018 participant identities are generally anonymized. B01 and N10 are
# identified in the overview; N17 is identified in the NU system papers, with
# distinct systems for HUB and SPO. The DSP-AGH author's thesis identifies N08,
# and the team's challenge description identifies its sprocket-based model.
_VCC2018 = {
    "HUB-B01": "sprocket",
    "SPO-B01": "sprocket",
    "HUB-N08": "sprocket",
    "HUB-N10": "ASR_feature_LSTM_VC",
    "SPO-N10": "ASR_feature_LSTM_VC",
    "HUB-N17": "DNN_DMDN_VC",
    "SPO-N17": "two_stage_DNN_VC",
}

# VCC 2020 overview, Table 2: task and team identify the conversion model.
# T18/T30 have no published descriptions. Task1 T10 and Task2 T27 list two
# models without a per-recording distinction, so neither is guessed here.
_VCC2020_TASK1 = {
    "01": "PPG_Tacotron_VC",
    "02": "PPG_Tacotron_VC",
    "03": "AutoVC",
    "04": "VQ_VAE_VC",
    "06": "StarGAN_VC",
    "07": "NAUTILUS",
    "08": "VTLN_spectral_differential_VC",
    "09": "AutoVC",
    "11": "ASR_feature_LSTM_VC",
    "12": "ADAGAN_VC",
    "13": "PPG_Tacotron_VC",
    "14": "one_shot_VC",
    "16": "CycleVAE",
    "17": "Cotatron",
    "19": "VQ_VAE_VC",
    "20": "VQ_VAE_VC",
    "21": "CycleGAN_VC",
    "22": "ASR_TransformerTTS_VC",
    "23": "Transformer_VC",
    "24": "PPG_Tacotron_VC",
    "25": "PPG_CBHG_VC",
    "26": "one_shot_VC",
    "27": "ASR_TransformerTTS_VC",
    "28": "Tacotron_VC",
    "29": "PPG_CBHG_VC",
    "31": "Parrotron",
    "32": "ASR_Tacotron_VC",
    "33": "ASR_Tacotron_VC",
}
_VCC2020_TASK2 = {
    "02": "PPG_Tacotron_VC",
    "03": "AutoVC",
    "05": "PPG_IAF_VC",
    "06": "StarGAN_VC",
    "07": "NAUTILUS",
    "08": "VTLN_spectral_differential_VC",
    "09": "AutoVC",
    "10": "ASR_feature_LSTM_VC",
    "11": "ASR_feature_LSTM_VC",
    "12": "ADAGAN_VC",
    "13": "PPG_Tacotron_VC",
    "15": "AutoVC",
    "16": "CycleVAE",
    "19": "VQ_VAE_VC",
    "20": "VQ_VAE_VC",
    "22": "ASR_TransformerTTS_VC",
    "23": "CycleVAE",
    "24": "PPG_Tacotron_VC",
    "25": "PPG_CBHG_VC",
    "26": "one_shot_VC",
    "28": "Tacotron_VC",
    "29": "PPG_CBHG_VC",
    "31": "Parrotron",
    "32": "ASR_Tacotron_VC",
    "33": "PPG_Transformer_VC",
}

ACOUSTIC_SYSTEMS = {
    **{f"asvspoof2015-{key}": value for key, value in _ASVSPOOF2015.items()},
    **{f"asvspoof2019-{key}": value for key, value in _ASVSPOOF2019.items()},
    **{f"vcc2018-{key}": value for key, value in _VCC2018.items()},
    **{f"vcc2020-Task1-team{key}": value for key, value in _VCC2020_TASK1.items()},
    **{f"vcc2020-Task2-team{key}": value for key, value in _VCC2020_TASK2.items()},
}
