from pathlib import Path
from artifact_io import read,verify
def main():
    here=Path(__file__).resolve().parent;manifest=read(here/'MANIFEST.sha256.json');verify(here,manifest)
    print('Package integrity OK (%d files); reuse five cells and run only five untouched timing cells; NOT CARLA validation.'%len(manifest))
if __name__=='__main__':main()
