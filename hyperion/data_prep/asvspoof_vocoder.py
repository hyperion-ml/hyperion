"""Published vocoder models for ASVspoof 2019 and VCC 2020 attacks.

Sources: https://arxiv.org/html/1911.01601 and
https://www.isca-archive.org/vccbc_2020/yi20_vccbc.pdf, Tables 2 and 4.
Only source- and task-qualified mappings with published details are included.
"""

ASVSPOOF2019_VOCODERS = {
    "A01": "WaveNet",
    "A02": "WORLD",
    "A03": "WORLD",
    "A05": "WORLD",
    "A07": "WORLD+GAN",
    "A08": "NSF",
    "A09": "Vocaine",
    "A10": "WaveRNN",
    "A11": "Griffin-Lim",
    "A12": "WaveNet",
    "A14": "STRAIGHT",
    "A15": "WaveNet",
    "A18": "MFCC-vocoder",
}

_VCC2020_BOTH = {
    "02": "WaveGlow",
    "03": "WaveRNN",
    "06": "WORLD",
    "07": "WaveNet",
    "08": "WORLD",
    "09": "ParallelWaveGAN",
    "10": "WaveNet",
    "11": "WaveNet",
    "12": "AHOcoder",
    "13": "WaveNet",
    "16": "ParallelWaveGAN",
    "19": "ParallelWaveGAN",
    "20": "ParallelWaveGAN",
    "22": "ParallelWaveGAN",
    "24": "LPCNet",
    "25": "WaveRNN",
    "26": "Griffin-Lim",
    "27": "ParallelWaveGAN",
    "28": "WaveRNN",
    "29": "LPCNet",
    "31": "WaveGlow",
    "32": "WaveRNN",
    "33": "ParallelWaveGAN",
}
_VCC2020_TASK1 = {
    **_VCC2020_BOTH,
    "01": "ParallelWaveGAN",
    "04": "WaveNet",
    "14": "NSF",
    "17": "MelGAN",
    "21": "MelGAN",
    "23": "ParallelWaveGAN",
}
_VCC2020_TASK2 = {**_VCC2020_BOTH, "05": "WORLD", "15": "MelGAN", "23": "WaveNet"}
VCC2020_VOCODERS = {
    **{f"Task1-team{k}": v for k, v in _VCC2020_TASK1.items()},
    **{f"Task2-team{k}": v for k, v in _VCC2020_TASK2.items()},
}

# The VCC 2018 overview identifies WaveNet for these Hub submissions only.
VCC2018_VOCODERS = {"HUB-N10": "WaveNet", "HUB-N17": "WaveNet"}
