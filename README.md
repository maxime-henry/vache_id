# Vache ID

Vache ID recognizes individual cows from photos and short videos. It runs entirely on
your computer in a browser-based workspace (interface in French; statistics and machine
learning terms such as threshold, epoch, learning rate, Rank-1 or mAP stay in English).
Every setting and metric has a **?** badge that explains it on hover (or tap on a phone). You can:

- **Test** a photo or clip and watch every step of the decision: each cow is boxed and,
  in a clip, followed from frame to frame, then recognized on its own. For the selected
  cow you see how each frame scores against every cow, the closest herd photo side by
  side, the fingerprint comparison behind the score, and an embedding map of the herd.
- **Direct** (live): film with the phone (or a webcam) and see every cow boxed and named
  continuously, each one followed from frame to frame.
- **Troupeau** (herd): build a library of cows from photos, clips or whole folders. These photos
  are what new captures are matched against, so confirming an identity teaches the
  system immediately, without retraining.
- **Modèles** (models): add pretrained networks, measure them on your herd and calibrate the match
  threshold from the score distributions.
- **Entraînement** (training): fine-tune a model on your herd with live loss and held-out accuracy curves.

## Start

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```powershell
uv sync
uv run vache-id
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and keep the terminal open while
you work. Use `--port` to pick another port and `--data` to store the library
somewhere other than `data\library`.

### On an iPhone

The interface adapts to phones: bottom tab bar, tap on **?** for help, and on the Test
page or a cow's page the picker offers the camera or the photo library (HEIC photos
arrive as JPEG; videos as MOV). The computer still does all the work, so start it so the
phone can reach it over the same Wi-Fi:

```powershell
uv run vache-id --host 0.0.0.0
```

The terminal prints the address to open on the phone, for example
`http://192.168.1.21:8765` (allow Python through the Windows firewall when asked). In
Safari, **Share → Sur l'écran d'accueil** installs it as an app. There is no login:
anyone on that network can use the app, so only do this on a network you trust.
Importing a whole folder needs a computer, since mobile browsers cannot pick folders.

#### Live camera (Direct)

The **Direct** tab films continuously, and each cow's box, name and score update on the
picture. **Calcul** chooses where frames are analyzed:

- **Téléphone** (default when the browser has WebGPU): detection, embeddings, tracking and
  matching all run on the phone with [onnxruntime-web](https://onnxruntime.ai): the
  detector on the CPU (WebAssembly, several threads), the ReID model on the graphics chip
  (WebGPU, else the CPU). Nothing is sent while filming: the computer only hands over the
  herd's embeddings and the models, exported to ONNX on first use (weights stored in
  float16: about 40 MB for the detector, 45 MB for a ViT-S model) and kept in the phone's
  cache. Results match the server's: same detector, scoring 100 region proposals instead
  of 1,000, and embeddings within 0.0005 cosine of the computer's. If the phone cannot
  (no WebAssembly, out of memory...), the page switches to the server on its own.
- **Serveur**: the phone sends a frame to the computer as soon as the previous one is
  analyzed, as before.

The first on-device start needs the computer to reach the internet once: it downloads
onnxruntime-web from npm (version pinned, checked against its SHA-512).
Browsers only open the camera on HTTPS pages (or on the computer itself at 127.0.0.1), so
start with `--https`:

```powershell
uv run vache-id --host 0.0.0.0 --https
```

Open the printed `https://` address in Safari. The certificate is self-signed (created once
in `data\library\tls`), so Safari warns once: **Afficher les détails → visiter ce site web**.
A home-screen app added from the `http://` address must be added again from the `https://` one.
On the server, the rate depends on the computer: about 1 to 1.5 frames per second on a CPU,
more on a GPU. On the phone, it depends on the phone (about 3 frames per second on a recent PC).
Each cow's embeddings are averaged over its good views, so keep a cow in frame for a few
seconds for a stable answer. The name uses the model's saved threshold and a margin of 0.05;
the screen stays awake while filming, and the camera stops when you leave the page.

#### From anywhere, with Tailscale (recommended)

[Tailscale](https://tailscale.com) (free for personal use) links the phone to the computer
from any network, 4G included, with a real HTTPS certificate: no Wi-Fi requirement, no
Safari warning, and only your own devices can reach the app.

1. Install Tailscale on the computer (`winget install Tailscale.Tailscale`) and on the
   iPhone (App Store), and sign in with the same account on both.
2. In the [admin console](https://login.tailscale.com/admin/dns), keep **MagicDNS** on and
   enable **HTTPS Certificates**.
3. Start the app normally (it stays on `127.0.0.1`, no `--host` nor `--https` needed), then
   publish it once to your devices:

   ```powershell
   uv run vache-id
   tailscale serve --bg 8765
   ```

4. `tailscale serve status` prints the address, for example
   `https://mon-pc.tail1234.ts.net`. Open it in Safari on the iPhone (Tailscale switched
   on) and use **Share → Sur l'écran d'accueil**.

The `serve` setting survives reboots; only `uv run vache-id` has to be running, so the
computer must stay on and awake. `tailscale serve reset` stops publishing.

#### On an AWS server, switched on only when needed

`deploy\aws.ps1` runs the app on a small EC2 server (`t4g.small`: 2 vCPU, 2 GB) with a real
HTTPS address and a password. Switched off, only its 16 GB disk and its fixed IP are billed
(about $5 a month); switched on, it costs about 2 cents an hour, up to about 8 cents while
the live camera or training keeps both CPUs busy (T4g CPU credits). The server switches itself
off after 30 minutes without a signed-in request (bots probing the address do not count).
Training there is slow (2 CPUs): train on the computer and send the result with `push-data`.

1. Install the [AWS CLI](https://aws.amazon.com/cli/) and sign in with `aws login`.
2. Create the server and send the herd. The first run creates `deploy\.env` (never
   committed) with a generated password, then a fixed IP whose
   [sslip.io](https://sslip.io) name (for example `15-237-1-2.sslip.io`) gets a Let's
   Encrypt certificate:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\deploy\aws.ps1 setup
   powershell -ExecutionPolicy Bypass -File .\deploy\aws.ps1 push-data
   ```

3. Open the printed `https://…sslip.io` address in Safari, sign in with the password from
   `deploy\.env`, then **Share → Sur l'écran d'accueil**.

Day to day, just open the app. When the server is off, the app's address shows **Démarrer le
serveur** instead of an error (a service worker keeps that page on the phone, so open the app
once while the server is on); it asks for the password the first time, and about a minute later
the app opens by itself. The button calls the **wake page** (its address is `WAKE_URL` in
`deploy\.env`), which can also be opened directly: when the server is off it asks for the same
password and shows the same button; when the server is already on it goes straight to the app. It
is an AWS Lambda function allowed only to start this server and read its state, and stays within
the Lambda free tier. Nothing else ever starts the server. From the computer, `start`
does the same and `stop` switches it off right away. The other commands are
`status`, `deploy` (send code changes), `wake` (update the wake page, for example after
changing the password; run `deploy` after it if its address changed), `pull-data` (bring the server's herd back to
`data\library`, the old one is kept as a backup), `logs`, `ssh` and `remove`. The server keeps
its own library: after adding cows from the phone, `pull-data` before training on the
computer, then `push-data`.

The app asks for a password whenever `VACHE_ID_PASSWORD` is set; without it (the default)
it opens directly as before.

## First run

1. **Modèles → Ajouter** on DINOv2. The weights (about 88 MB) download once. DINOv2 already
   separates coat patterns well without training. To compare, also add
   [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)
   (about 86 MB), which uses weights pretrained on web images rather than satellite imagery.
   The cow detector (Faster R-CNN MobileNetV3, about 74 MB) also downloads on first use.
2. **Troupeau → Importer un dossier.** Choose a folder with one subfolder per cow. Folder names
   become cow names:

   ```text
   my-herd/
     cow_012/  left.jpg  right.jpg  walk.mp4
     cow_047/  ...
   ```

   Clips add about one frame per second (up to 30 per clip). Exact duplicate images are
   skipped. Photos are re-encoded without metadata and stored in `data\library`. Each
   photo keeps the box of its largest cow, so add captures where the cow is alone or
   clearly the biggest.
3. **Modèles → Évaluer sur le troupeau**, then choose a threshold from the histogram.
4. **Test.** Drop a photo or clip that is not in the herd. If the result is right or
   the cow is new, confirm it with **Ajouter au troupeau**. Check the ear tag first; the herd is
   the ground truth.
5. **Entraînement** once you have several photos per cow. Start with **Derniers blocs**, a learning
   rate of 1e-4 and 6–10 epochs. The run keeps the epoch with the best held-out mAP,
   saves it as a new model and sets its threshold from the held-out photos.

## How a decision is made

A COCO-pretrained Faster R-CNN first boxes every cow in the image (up to 10). COCO often
labels cows seen from above or very close as another animal, so every animal class
counts, and overlapping or nested boxes are dropped. If no cow is found, the whole image
is used. Herd photos are cropped the same way, so queries and gallery look alike; models
trained before this change saw whole images and should be retrained on the crops.

Each cow crop is resized to 224 × 224 and turned into a 512-number feature vector
(*embedding*) with length 1. The similarity between two captures is the dot product of
their embeddings (cosine similarity): the sum of the "Accord" (agreement) row in the
fingerprint comparison of the Test view, which can also sort features by contribution and
show each feature's values on hover.
A cow's score is its best-matching herd photo. In clips, each box continues a cow seen in
the previous frames when the embeddings match, or when the boxes overlap and the
appearance does not clearly contradict it; when in doubt a new cow starts, because
merging two cows would corrupt both identities. Each cow's embeddings are averaged over
its good views only: views where the cow is cut off in a corner, covers less than 5% of
the image or is detected with a score below 0.6 are tracked but left out. The closest cow
is named when its score reaches the model's threshold and leads the runner-up by the
margin (0.05 by default; on the herd photos every wrong answer led by 0.036 or less).
Below the threshold the cow is reported as unknown; above it with a smaller lead, as
uncertain.

For the highest accuracy, enroll herd photos taken from the same viewpoint as the camera
you test with (a top-down pen photo and a head-on view at the feeding barrier share
little), retrain on them, then recalibrate the threshold with **Évaluer sur le troupeau**.

Detection takes about 0.5 s per frame on a CPU, so dropped clips are analyzed after the fact
(about one frame per second, 20 at most). The **Direct** tab analyzes the camera as fast as the
computer allows instead, frame after frame, with the same detection, tracking and decision.

## Where data is stored

Everything lives in the library folder (`data\library` by default, or `--data`):

- `library.sqlite3`: cows, photos (with the cow's `box` in pixels, found once by the
  detector), models (with their threshold and metrics) and the
  `embeddings` table. Each herd photo's embedding is computed once per model and cached
  there as a 512 × float32 BLOB (2,048 bytes), keyed by `model_id` and `photo_id`.
  Embeddings are removed with their photo or model.
- `photos\<id>.jpg` and `photos\<id>_thumb.jpg`: the normalized herd photos.
- `models\<id>.pth`: model weights.

The embedding of a capture dropped on the Test page is computed in memory and never
saved; the capture itself is kept only if you add it to the herd. Live camera frames are
never saved either. `tls\cert.pem` and `tls\key.pem` hold the self-signed certificate used by `--https`.
`ondevice\` holds what the phone downloads for on-device analysis (ONNX exports of the detector
and of each model, and onnxruntime-web): rebuilt on demand, so it can be deleted and is not
copied by `deploy\aws.ps1 push-data`.

Fine-tuning uses batches of several cows with several photos each and a batch-hard
triplet loss: each photo's least similar same-cow photo must be closer than its most
similar other-cow photo by the margin. Horizontal flips are not used because a mirrored
coat pattern belongs to no real cow.

## Reading the numbers honestly

- **Rank-1** is the share of photos whose own cow scores highest. **mAP** also rewards
  ranking all of a cow's photos above other cows.
- **Évaluer sur le troupeau** matches each herd photo against all the others. Photos from the
  same session look alike, so this is optimistic, and even more so for a model trained
  on those photos.
- The held-out numbers in **Entraînement** use photos the model never trained on, but they still
  come from the same sessions. For a real estimate, test with photos from a different
  day and include cows that are not in the herd.

## Sample data

For a quick trial, the [FriesianCattle2017](https://doi.org/10.5523/bris.2yizcfbkuv4352pzc32n54371r)
dataset (University of Bristol, Non-Commercial Government Licence) has top-down photos of
89 Holstein-Friesian cows organized in one folder per cow. Keep downloaded data inside
`data\`; it is excluded from git.

## Development

```powershell
uv run python -m unittest discover -s tests
```

The API lives in [vache_id/server.py](vache_id/server.py) and is documented at
[http://127.0.0.1:8765/docs](http://127.0.0.1:8765/docs) while the app runs. The web
interface in [vache_id/web](vache_id/web) is plain HTML, CSS and JavaScript modules with
no build step.

Vache ID started as a fork of the HSWT Grünschwaige Research Farm cow
re-identification project.
