"""Install the supplemental bound only in the given staged trial."""
from pathlib import Path
import shutil


def stage(folder):
    package = Path(folder)/'l2_field'
    target = package/'contact.py'
    source = target.read_text()
    anchor = '_install_geometry_cache(sys.modules[__name__])'
    if source.count(anchor)!=1 or 'from .projection_contact import' in source:
        raise ValueError("Unrecognized collision certificate stage")
    source = source.replace(anchor, anchor+'\nfrom .projection_contact import install as _install_direct_bound\n_install_direct_bound(sys.modules[__name__])')
    compile(source,str(target),'exec')
    shutil.copyfile(str(Path(__file__).with_name('projection_contact.py')),str(package/'projection_contact.py'))
    target.write_text(source)
