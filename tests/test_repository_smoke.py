from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RepositorySmoke(unittest.TestCase):
    def test_entrypoint(self):
        import ast

        path = ROOT / "ml/train_model.py"
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        compile(tree, str(path), "exec")
        names = {getattr(item, "name", None) for item in tree.body}
        names.update(item.id for item in ast.walk(tree) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store))
        self.assertIn("engineer_features", names)

    def test_python_sources_compile(self):
        for relative in (
            'ml/train_model.py',
            'producers/news_producer.py',
            'producers/price_producer.py',
            'spark/stream_processor.py',
        ):
            with self.subTest(path=relative):
                compile((ROOT / relative).read_bytes(), relative, "exec")

    def test_backend_package_json_scripts(self):
        import json

        manifest = json.loads((ROOT / "backend/package.json").read_text())
        self.assertTrue(manifest["scripts"]["start"].strip())
        self.assertTrue(manifest.get("dependencies") or manifest.get("devDependencies"))


if __name__ == "__main__":
    unittest.main()
