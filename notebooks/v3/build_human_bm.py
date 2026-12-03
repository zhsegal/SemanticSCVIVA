"""Full 5K cohort of GSE299207 (Yip et al., Blood 2025): 21 bone-marrow trephines, 4 Ctrl / 2 MGUS / 5 SM / 10 MM.

Same reader, QC and layout as ``build_mm_xenium.py`` (which keeps the 4 Ctrl + 6 MM used by notebooks 06-08);
only the sample list and the output name differ. Run on a compute node:

    bsub -q short -n 4 -R "rusage[mem=16000]" bash notebooks/v3/_run_py.sh notebooks/v3/build_human_bm.py

Output: <ROOT>/Data/mm_xenium_all21.h5ad
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_mm_xenium as B

B.SAMPLES = [
    ("GSM9035023", "Ctrl-1", "Ctrl", "M"), ("GSM9035024", "Ctrl-2", "Ctrl", "F"),
    ("GSM9035025", "Ctrl-3", "Ctrl", "F"), ("GSM9035026", "Ctrl-4", "Ctrl", "M"),
    ("GSM9035027", "MGUS-1", "MGUS", "F"), ("GSM9035028", "MGUS-2", "MGUS", "M"),
    ("GSM9035029", "MM-1", "MM", "F"), ("GSM9035030", "MM-2", "MM", "M"), ("GSM9035031", "MM-3", "MM", "F"),
    ("GSM9035032", "MM-4", "MM", "M"), ("GSM9035033", "MM-5", "MM", "M"), ("GSM9035034", "MM-6", "MM", "M"),
    ("GSM9035035", "MM-7", "MM", "F"), ("GSM9035036", "MM-8", "MM", "M"), ("GSM9035037", "MM-9", "MM", "F"),
    ("GSM9035038", "MM-10", "MM", "F"),
    ("GSM9035039", "SM-1", "SM", "F"), ("GSM9035040", "SM-2", "SM", "M"), ("GSM9035041", "SM-3", "SM", "F"),
    ("GSM9035042", "SM-4", "SM", "M"), ("GSM9035043", "SM-5", "SM", "M"),
]
B.OUT_NAME = "mm_xenium_all21.h5ad"
B.EXCLUDED = "GSM9035044 RM (377-plex panel); GSM9035090 (mouse)"

if __name__ == "__main__":
    B.main()
