# Manual-Access Datasets

These directories are placeholders for datasets that require manual access requests.

## FaceForensics++ (`ffpp/`)
- **URL**: https://github.com/ondyari/FaceForensics
- **Access**: Fill out the Google Form linked in the repo README.
- **Expected structure**: Place extracted frames in `ffpp/real/` and `ffpp/fake/`.

## Celeb-DF (`celebdf/`)
- **URL**: https://github.com/yuezunli/celeb-deepfakeforensics
- **Access**: Email the authors with your affiliation.
- **Expected structure**: Place extracted frames in `celebdf/real/` and `celebdf/fake/`.

## DFDC (`dfdc/`)
- **URL**: https://ai.facebook.com/datasets/dfdc/
- **Access**: Agree to competition terms on Kaggle or the FB AI page.
- **Expected structure**: Place extracted frames in `dfdc/real/` and `dfdc/fake/`.

## After downloading
Once you have access, place images in `{dataset}/real/` and `{dataset}/fake/` subfolders.
Then run evaluation:
```bash
python src/eval/evaluate.py --data_dir data/ffpp
```
