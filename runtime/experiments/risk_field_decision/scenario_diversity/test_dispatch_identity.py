import hashlib
import unittest
from audit_interaction_levels import SOURCES,DEPENDENCIES,expected_dependencies


class ReviewedVariants(unittest.TestCase):
    def setUp(self):
        self.old={n:hashlib.sha256((SOURCES/n).read_bytes()).hexdigest() for n in DEPENDENCIES}
        self.new=dict(self.old)
        self.new['level_persistence.py']=hashlib.sha256((SOURCES.parent/'continuous_dispatch/level_persistence.py').read_bytes()).hexdigest()
    def test_original_frozen_identity_remains_accepted(self):
        self.assertEqual(expected_dependencies(dict(policy_hashes=self.old)),self.old)
    def test_reviewed_dispatch_variant_matches(self):
        self.assertEqual(expected_dependencies(dict(policy_hashes=self.new)),self.new)
    def test_arbitrary_declared_level_hash_not_trusted(self):
        bad=dict(self.new);bad['level_persistence.py']='f'*64
        self.assertNotEqual(expected_dependencies(dict(policy_hashes=bad)),bad)
    def test_changing_emergency_helper_not_trusted(self):
        bad=dict(self.new);bad['safe_wait.py']='f'*64
        self.assertNotEqual(expected_dependencies(dict(policy_hashes=bad)),bad)


if __name__=='__main__':unittest.main()
