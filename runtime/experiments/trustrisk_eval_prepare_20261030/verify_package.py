from pathlib import Path
from artifact_io import read,verify
def main():
    folder=Path(__file__).resolve().parent;manifest=read(folder/'MANIFEST.sha256.json');verify(folder,manifest)
    print('Evaluation/preparation package integrity OK (%s files); offline only, not a CARLA or model approval.'%len(manifest))
if __name__=='__main__':main()
