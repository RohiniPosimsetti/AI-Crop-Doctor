import os
import sys
import tempfile
import unittest
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import app


class CropDoctorTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()

    def test_index_page_loads(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)

    def test_predict_requires_image(self):
        response = self.client.post('/predict')
        self.assertEqual(response.status_code, 400)

    def test_predict_returns_result_for_valid_image(self):
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            img = Image.new('RGB', (224, 224), color=(255, 0, 0))
            img.save(tmp.name)
            tmp_path = tmp.name

        with open(tmp_path, 'rb') as f:
            response = self.client.post('/predict', data={'image': (f, 'test.png')}, content_type='multipart/form-data')

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload['success'])
        self.assertIn('disease', payload)

        os.remove(tmp_path)


if __name__ == '__main__':
    unittest.main()
