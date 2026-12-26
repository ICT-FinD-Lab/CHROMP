"""Bundle checks use a local ZIP fixture, including on source-only checkouts."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import fetch_results


class ReferenceBundleChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / 'fixture.zip'
        self.member = 'reference/diagnostics/scores.csv'
        self.data = b'key,score\nexample,0.5\n'
        with ZipFile(self.archive, 'w') as bundle:
            bundle.writestr(self.member, self.data)
        self.spec = dict(size=self.archive.stat().st_size, sha256=sha256(self.archive.read_bytes()).hexdigest(),
                         files=[dict(path=self.member, sha256=sha256(self.data).hexdigest())])
        swap = patch.object(fetch_results, 'REFERENCE', self.spec)
        swap.start()
        self.addCleanup(swap.stop)

    def test_local_archive_and_existing_files_are_checked_offline(self):
        self.assertEqual(fetch_results.install(self.root, self.archive), 1)
        with patch.object(fetch_results, 'urlopen', side_effect=AssertionError('unexpected network')):
            self.assertEqual(fetch_results.install(self.root), 1)
        target = self.root / self.member
        target.write_bytes(b'local changes')
        with self.assertRaisesRegex(ValueError, 'Checksum'):
            fetch_results.install(self.root, self.archive)
        self.assertEqual(target.read_bytes(), b'local changes')

    def test_damaged_download_never_creates_an_installation(self):
        self.archive.write_bytes(self.archive.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'archive'):
            fetch_results.install(self.root, self.archive)
        self.assertFalse((self.root / 'reference').exists())

    def test_wrong_member_digest_is_rejected_before_publish(self):
        self.spec['files'][0]['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Checksum'):
            fetch_results.install(self.root, self.archive)
        self.assertFalse((self.root / 'reference').exists())

    def test_unexpected_member_is_rejected(self):
        self.spec['files'][0]['path'] = 'reference/different.csv'
        with self.assertRaisesRegex(ValueError, 'Unexpected'):
            fetch_results.install(self.root, self.archive)
        self.assertFalse((self.root / 'reference').exists())

    def test_missing_bundle_gives_a_command_without_fetching(self):
        with self.assertRaisesRegex(FileNotFoundError, 'fetch_results.py'):
            fetch_results.check_reference(self.root)
