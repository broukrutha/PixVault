# PixVault

PixVault helps people protect their photos from face recognition and deepfake tools, and helps them respond when a fake appears. It runs on your own computer.

![The home page: a face engraved in fine lines, with a light that shows the points software reads](docs/home.jpg)

| Page | What it does |
|---|---|
| **Protect** | Finds the faces in a photo, makes small changes that make them harder for software to match, removes hidden location data, and tests the result. |
| **Check a copy** | Compares a copy you found with your original or its seal, and marks what was edited. Re-saving, resizing and cropping do not count as editing. |
| **Take down** | Writes a removal request with the details each rule asks for: India's IT Rules, the US TAKE IT DOWN Act, the EU Digital Services Act, or copyright. |
| **How it works** | Measured results and limits, in plain words. |

As you scroll, the cloak passes over the face. The portrait stays the same while the points behind it scatter. The bars are real numbers from a face recogniser, before and after protection.

![The cloak passing over the engraved face, next to 512 numbers that are changing](docs/cloak.jpg)

![A protected photo compared with its original, with the result from three face recognisers](docs/protect.jpg)

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/broukrutha/PixVault.git
cd PixVault
python -m venv venv
```

Turn the environment on. On Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

Then install and start it:

```bash
pip install -r requirements.txt
```

```bash
python app.py
```

Your browser opens at `http://localhost:5000`. `python server.py` does the same without opening a browser. The first photo takes longer because about 385 MB of recognition models are downloaded once and checked against known hashes.

## Command line

```bash
python -m pixvault protect photo.jpg --strength high
```

```bash
python -m pixvault check copy.jpg --original photo.jpg
```

`check` exits with 0 for the same photo, 1 for a changed one, and 2 when it cannot tell. `check_hash.py` still works for scripts written for version 1.

## Does it work?

Partly, and it depends on the strength. We protected five portraits and compared each with its own original, after JPEG compression at quality 75. That is the easiest match a recogniser can get. The two recognisers below are never used by PixVault itself.

| Strength | InsightFace ArcFace still matched | dlib still matched | Similarity to the original (SSIM) |
|---|---|---|---|
| None | 5 of 5 | 5 of 5 | 1.000 |
| Subtle | 5 of 5 | 4 of 5 | 0.995 |
| Balanced (default) | 3 of 5 | 0 of 5 | 0.990 |
| Strong | 1 of 5 | 0 of 5 | 0.985 |
| Maximum | 0 of 5 | 0 of 5 | 0.977 |

A match means a cosine similarity of 0.30 or more for InsightFace (`w600k_r50`), or a distance under 0.6 for dlib. Five portraits is a small sample, and the app's "Well hidden" margin was set using the same five. Treat these as a guide.

**Limits**

- Researchers have trained recognisers that see through cloaks like these ([Radiya-Dixit et al.](https://arxiv.org/abs/2106.14851)). A cloak that works today may not work later.
- We tested face matching. We did not test the output of deepfake generators.
- It does nothing for clear photos of you that are already public.
- Strong and Maximum leave marks on smooth skin that people can see.

**Checking for edits.** On our test photos the seal caught 36 of 36 face-swapped copies, including re-compressed, half-size and cropped ones, and wrongly flagged 1 of 150 honest copies that had been randomly re-saved, resized, cropped or filtered. The thresholds were tuned partly on these photos. A light blur over a face can go unnoticed.

## How it works

1. **Find.** MTCNN finds every clear face, and you choose which to protect.
2. **Cloak.** PixVault adjusts brightness inside each face until FaceNet and ArcFace stop matching it. While it works it simulates cropping, resizing and JPEG compression so the change survives posting.
3. **Test.** A second FaceNet model, never used in step 2, checks the result. If it still matches, the app says so.
4. **Seal.** A signed file (Ed25519) records the pixel hash, a tiny version of the photo, and a 64 by 64 grey copy of each face. Keep it private. Its date comes from your computer's clock, so it is not a trusted timestamp.

The five methods are PixVault's own versions of ideas from [Fawkes](https://arxiv.org/abs/2002.08327), [LowKey](https://arxiv.org/abs/2101.07922), Ulixes and AMT-GAN, not the authors' code.

## Privacy and security

- The server answers only on your own computer. Requests from other websites are refused.
- Photos stay in memory. They are never written to disk, and the page asks the server to forget a photo as soon as it has the result.
- The page loads nothing from other sites. Fonts are included.
- Model files are loaded with a restricted reader that cannot run code.

| Setting | Default | |
|---|---|---|
| `PIXVAULT_HOST` | `127.0.0.1` | `0.0.0.0` shares it on your network. There is no login, so only do this on a network you trust. |
| `PIXVAULT_PORT` | `5000` | |
| `PIXVAULT_HOME` | `~/.pixvault` | Models and your signing key |
| `PIXVAULT_MAX_UPLOAD_MB` | `25` | |
| `PIXVAULT_MAX_FACES` | `6` | |

## Development

```bash
pip install -r requirements-dev.txt
```

```bash
pytest -m "not models"
```

`pytest` on its own also runs the recognisers. The browser tests need `playwright install chromium` once.

```text
pixvault/
  engine.py     cloaking            seal.py       seals and edit detection
  audit.py      recogniser tests    takedown.py   removal requests
  faces.py      face detection      report.py     evidence report
  models.py     model downloads     api.py        web server
  imaging.py    safe image reading  web/          the page (no build step)
tools/          builds the engraved face
tests/
.claude/skills/ skills for Claude Code, including the one used for the design
```

## Credits and licences

The interface was designed with the [UI/UX Pro Max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill) skill (MIT). The font is Archivo (SIL Open Font License). The test photo is a NASA portrait in the public domain.

Motion uses [GSAP](https://gsap.com), included in `pixvault/web/vendor` under its [standard licence](https://gsap.com/standard-license), which is free for sites and apps but not for tools that compete with Webflow. The engraved face is built from the generic face model in [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0). It is not a real person. The 3D drawing is PixVault's own WebGL code.

The page respects the "reduce motion" setting, and shows a still picture where WebGL is not available.

The recognition models come from [facenet-pytorch](https://github.com/timesler/facenet-pytorch) and [facexlib](https://github.com/xinntao/facexlib). They were trained on datasets with their own terms, so check those before any commercial use.

The removal requests are drafts to help you. They are not legal advice.

## Developer

**R Broukrutha**, B.Tech student, Gokaraju Rangaraju Institute of Engineering & Technology (GRIET)
