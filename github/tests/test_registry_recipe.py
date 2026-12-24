import hashlib,json,tempfile,unittest
from pathlib import Path
from paaeval.common import atomic_json,sha
from paaeval.reconstruct_registry import encode,rebuild
class ExactManifest(unittest.TestCase):
    def test_reconstruct_from_official_ordinals(self):
        with tempfile.TemporaryDirectory() as where:
            root=Path(where);c=root/"clicks.csv";a=root/"original.json";b=root/"recipe.json";d=root/"restored.json"
            c.write_text("dataset,image_stem,click_type,x,y,w,h\nCOCO,i,next,8,3,10,10\nCOCO,i,first,2,6,10,10\nCOCO,i,first,7,3,10,10\n")
            atomic_json(a,{"records":[{"dataset":"original_coco","id":"i","points":[[7,3],[2,6]],"shape":[10,10]}]})
            q=encode(a,c,sha(c));self.assertNotIn("points",q["manifest_without_coords"]["records"][0])
            atomic_json(b,q)
            self.assertEqual(rebuild(b,c,d),1);self.assertEqual(d.read_bytes(),a.read_bytes())
            c.write_text(c.read_text().replace("2,6","2,4"))
            with self.assertRaises(ValueError):rebuild(b,c,root/"wrong.json")
