# Vache ID

Vache ID recognizes individual cows from photos and short videos. It runs entirely on
your computer in a browser-based workspace (interface in French; statistics and machine
learning terms such as threshold, epoch, learning rate, Rank-1 or mAP stay in English).
Every setting and metric has a **?** badge that explains it on hover (or tap on a phone). You can:

- **Identifier** (identify): on a phone it opens straight on the camera (**En direct**): each cow is
  boxed and named continuously, and the cow in front of the camera gets a large card with her number
  and **Lait OK**, or the teats whose milk must stay out of the tank and until when (the phone
  buzzes once per named cow, longer for an exclusion, where the browser allows it). Offline, the
  milk instructions are a kept copy: verify them before milking. **Prendre une photo** freezes a
  frame and opens its analysis. **Photo ou vidéo** analyzes a photo or clip. When a cow is named,
  one tap confirms it (**Oui, c'est 7960**); otherwise the app asks **Quelle vache est-ce ?** with
  photos of the closest cows, her ear tag when it was read, her number to type, or a new cow.
  Each answer adds her best views to her record, with **Annuler** to take it back. On the PC
  running Vache ID, **Réglages experts** hold the model and threshold, and the analysis
  also shows the closest cows' scores, the fingerprint comparison and the embedding map.
- **Troupeau** (herd): manage cows by their unique, digits-only ear-tag number, with an optional
  name. **À identifier** lists the cows a census could not name, to answer with one tap. **À
  filmer** lists what each cow's photos still lack (another day, a side, the head, sharper
  views); on a phone, tap it to unfold it. On a cow's page, **⋯** holds merging and deleting. The register shows birth dates, photos and active milk exclusions, with **Sans numéro**
  and **Lait à écarter** filters. Search by name or number, including from the top bar as
  you scroll. Existing numeric identifiers keep their leading zeros; text-only identifiers
  become optional names on records that still need a number. Open a cow's profile to enter
  her date of birth and select one or more teats whose milk must stay out of the tank.
  For example, select **ARD** (*arrière droit*)
  on cow **8034** for **7 days**.
  Today is day 1, and the displayed end date is included. Each teat has its own end date.
  Merging duplicate cows keeps the later exclusion date for each teat.
- **Modèles** (models): add pretrained networks and measure them on your herd. The default model's
  threshold calibrates itself on the herd after each change; you can still set one by hand.
- **Entraînement** (training): fine-tune a model on your herd with live loss and held-out accuracy
  curves. Once enough cows have been confirmed, retraining is suggested with one button.

## Start

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```powershell
uv sync
uv run vache-id
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and keep the terminal open while
you work. Use `--port` to pick another port and `--data` to store the library
somewhere other than `data\library`.

**Modèles** and **Entraînement** are only available from a loopback address such as
`http://127.0.0.1:8765` on the PC running Vache ID. The deployed app and other devices on the
local network can use existing models for identification and census, but cannot manage,
calibrate or train them. Prepare the models on the PC before syncing the library to the server.

### On an iPhone

The interface adapts to phones: bottom tab bar, larger touch controls, tap on **?** for help, and on the Identifier,
Troupeau or a cow's page the picker offers the camera or the photo library. Several videos can be picked at once
for a census: Safari hands over the original clips at full resolution (it re-encodes them first, which can take a
moment), and the app turns HEIC photos into JPEG. The census sends the files one at a time with upload progress and
keeps the screen on; locking the phone or leaving Safari cuts the upload, and **Reprendre** then continues with
the remaining files. Full-resolution clips are large (a few hundred MB for 30 s of 4K): over a mobile connection,
film in 1080p (Réglages → Appareil photo → Enregistrement vidéo). To connect to the computer over the same Wi-Fi:

```powershell
uv run vache-id --host 0.0.0.0
```

The terminal prints the address to open on the phone, for example
`http://192.168.1.21:8765` (allow Python through the Windows firewall when asked). In
Safari, **Share → Sur l'écran d'accueil** installs it as an app. There is no login:
anyone on that network can use the app, so only do this on a network you trust.
Importing a whole folder needs a computer, since mobile browsers cannot pick folders.
The little cow marks active work (such as preparing the camera or analyzing a capture).
It stays still if your device is set to reduce motion. Running Vache ID on your own
computer, rather than opening the AWS-hosted app, incurs no Vache ID AWS compute charges.

#### Live camera (Identifier → En direct)

On a phone, **Identifier** opens on the camera and starts it (the browser asks for camera access
the first time). **En direct** films continuously, and each cow's box, name and score update on
the picture. Below it, a large card answers for the cow in front of the camera: her number and
name, then **Lait OK** in green or **Lait à écarter** in orange with each teat and its last day.
That cow is always the biggest in view, recognized or not, so a neighbour's answer is never shown
for her. Her coat names her only after 3 good views (**Reconnaissance…** until then).
**À confirmer** or **Inconnue** means the app is not sure: **Prendre une photo** to say who she
is. The button at the top right of the picture switches between the back and front cameras.
Where frames are analyzed is chosen on its own: on the phone when its browser has WebGPU, else
on the server. **Calcul** below the picture forces one, on the phone as on the PC (the photo page
has the same choice); on the PC running Vache ID, **Réglages experts** also pick another model:

- **Téléphone** (default when the browser has WebGPU): detection, embeddings, tracking and
  matching all run on the phone with [onnxruntime-web](https://onnxruntime.ai): the
  detector on the CPU (WebAssembly, several threads), the ReID model on the graphics chip
  (WebGPU, else the CPU). The computer hands over the herd's embeddings and the models, exported to ONNX on first use (weights stored in
  float16: about 40 MB for the detector, 45 MB for a ViT-S model) and kept in the phone's
  cache. Results match the server's: same detector, scoring 100 region proposals instead
  of the server's 300, and embeddings within 0.0005 cosine of the computer's. If the phone cannot
  (no WebAssembly, out of memory...), the page switches to the server on its own.
- **Serveur**: the phone sends a frame to the computer as soon as the previous one is
  analyzed, as before.

In both modes, ear tags are read by your server while you film, when it answers: the phone sends
it sharp crops of each cow, one at a time and 8 per cow at most, until her tag is decided. They are
read and not kept. The same herd number on two good views names the cow; one reading only
suggests her; a tag and a confident coat that name different cows show **À confirmer**. The camera
never waits for a reading: with the server off or slow, coats are recognized without it.

Once **Téléphone** has run with the server on, the phone keeps the app, the models and the
herd it received: when the server is off or out of reach (at the barn, or switched off to
save money), the app still opens, says so in an orange banner with a **Démarrer le serveur**
link. Both **En direct** and photos in **Photo ou vidéo** can identify cows using the
downloaded models and last saved herd, without uploading the photo, and cows identified then
are kept on the phone until the server is back (see Where data is stored). Photos analyzed on
the phone do not read ear tags; for a model that has not been downloaded yet, leave the server
on for the first analysis. Video files, ear tags, fingerprint comparisons, embedding maps and
training still need the server.
While filming, a line on the picture says what to do when no cow can be recognized well:
come closer, step back, film the cow whole and from the side, or keep filming a few seconds.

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
seconds for a stable answer. The name uses the model's threshold, a margin of 0.05 and the side
rule (see How a decision is made);
the screen stays awake while filming, and the camera stops when you switch modes or leave the page.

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
HTTPS address and a password. Switched off, only its 16 GB disk is billed (about $1.50 a
month); switched on, it costs about 2.5 cents an hour (server and public IP), up to about
9 cents while the live camera or training keeps both CPUs busy (T4g CPU credits). The server
switches itself off after 30 minutes without a signed-in request (bots probing the address do
not count). To train there, use **boost mode** (below).

The address is a free [DuckDNS](https://www.duckdns.org) name, for example
`maferme.duckdns.org`. A stopped EC2 server gets a new public IP at every start, so the server
points the name to it as it boots (`deploy\duckdns.sh`), and Caddy gets a Let's Encrypt
certificate for the name. Without DuckDNS, `setup` reserves a fixed IP instead (an Elastic IP,
about $3.60 a month more, billed even while the server is off) and uses its
[sslip.io](https://sslip.io) name, for example `15-237-1-2.sslip.io`.

1. Install the [AWS CLI](https://aws.amazon.com/cli/) and sign in with `aws login`.
2. Sign in on [duckdns.org](https://www.duckdns.org) (with a GitHub or Google account, for
   example) and add a subdomain, for example `maferme`. The account's token is shown at the top
   of the page.
3. Wait for a successful **Release** workflow on `main`, then run `setup`. The first run creates
   `deploy\.env` (never committed) with a generated
   password. Since no DuckDNS name is set yet, it then offers to reserve a fixed IP: answer no,
   fill in `DUCKDNS_DOMAIN=maferme` (the subdomain only) and `DUCKDNS_TOKEN=…` in `deploy\.env`,
   and run `setup` again. Then send the herd:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\deploy\aws.ps1 setup
   powershell -ExecutionPolicy Bypass -File .\deploy\aws.ps1 push-data
   ```

4. Open the printed `https://….duckdns.org` address in Safari, sign in with the password from
   `deploy\.env`, then **Share → Sur l'écran d'accueil**.

A server set up earlier with a fixed IP moves to DuckDNS with `dns`, once the two settings are
filled in. `dns` checks them, switches the address, updates the server and the wake page,
restarts the server without the fixed IP, then releases it. The password stays the same, but the
address changes: on the iPhone, delete the home-screen app, then add it again from the new
address.

Day to day, just open the app. It shows the herd as last saved at once, then updates it from the
server; until the server has answered, milk instructions are marked as a saved copy. The herd list,
the cows' cover photos and the records already opened stay readable offline. The saved copy is
tidied on its own: deleted cows and old files go, and thumbnails are capped. When a new version of
the app arrives while it is open, a message offers **Actualiser**. When the server is off, the phone opens its own copy of the app
(a service worker keeps it, so open the app once while the server is on) with an orange banner:
**Identifier** still recognizes cows from photos or the live camera (see Live camera above), and **Démarrer le
serveur** opens the start page, which asks for the password the first time; about a minute later
the app opens by itself. That page calls the **wake page** (its address is `WAKE_URL` in
`deploy\.env`), which can also be opened directly: when the server is off it asks for the same
password and shows the same buttons; when the server is already on it goes straight to the app.
It is an AWS Lambda function that may only start, stop and resize this server and read its
state, and it stays within the Lambda free tier. Nothing else ever starts the server. From the
computer, `start` does the same and `stop` switches it off right away. The other commands are
`status` (state, instance type and address), `deploy` (apply the latest GitHub release, below), `boost`
(below), `dns` (above), `wake` (update the wake page, for example after changing the password or
the instance types; run `deploy` after it if its address changed), `pull-data` (bring the
server's herd back to `data\library`, the old one is kept as a backup), `logs`, `ssh` and
`remove`. The server keeps its own library: after adding cows from the phone, `pull-data` before
training on the computer, then `push-data`.

##### Boost mode, for training

Training on the small server is slow (2 CPUs). **Démarrer en mode puissant**, on the start page
and the wake page, starts the same server as a `c7g.2xlarge` instead: 8 vCPU and 16 GB, with the
same disk and herd. It costs about 35 cents an hour instead of 2.5, so it switches itself off
after 15 minutes without use instead of 30. Every normal start (**Démarrer le serveur**, `start`)
brings back the small server. From the computer, `boost` does the same. On a running small
server, `boost` restarts it after asking, since that interrupts any analysis or training in
progress. The two types are `INSTANCE_TYPE` and `BOOST_INSTANCE_TYPE` in `deploy\.env`. Both must
be arm64 (Graviton) types, for example `c7g.4xlarge` for 16 vCPU. Run `wake` after changing them.
The prices shown on the pages are for the default types.

##### Code updates

Only the [Release workflow](.github/workflows/image.yml) on `main` publishes production code. It
builds an arm64 image on GitHub, then publishes its immutable digest and the matching Compose, Caddy,
server maintenance and wake Lambda files as a [GitHub release](https://github.com/maxime-henry/vache_id/releases).
EC2 pulls that release; it never builds an image or receives application files from your PC. The
public release and GHCR image require no AWS or GitHub credentials in the workflow for deployment.

For an existing server, once the first Release run succeeds, start the server and run
`powershell -ExecutionPolicy Bypass -File .\deploy\aws.ps1 deploy` once to install the boot updater.
This preserves the EC2 instance, disk, herd, and Docker volumes. Later, waking the server applies
the newest release; if the server is already on, run `deploy` to apply it without waiting for the
next wake. `deploy` does not start a stopped instance. If a download fails, the running stack is left
alone. If a new stack fails its startup checks, the updater restores the prior Compose stack without
building. Use `sudo journalctl -u vache-id-release` on EC2 to see failures.

`deploy` still copies your gitignored settings directly to the host; they are not in the release.
`push-data` and `pull-data` remain explicit herd transfers. Run `wake` separately to update the
Lambda from the published `wake.zip`. Do not mark unrelated GitHub releases as **Latest** on this
repository: the updater uses the latest production release's assets.

##### Infrastructure (Terraform)

[deploy/terraform](deploy/terraform) manages the existing EC2 instance (including its root EBS
volume), security group and rules, wake Lambda and its URL, IAM policy, and log group. It does not
deploy the app. The existing VPC, subnet, SSH key pair, and DuckDNS account stay external.
Terraform protects the instance from replacement; it leaves the current instance type to
normal/boost mode and leaves the Lambda ZIP and environment to `aws.ps1 wake`.

On the Windows machine that owns the deployment, state and private inputs live outside the
repo in `%LOCALAPPDATA%\VacheID\terraform`. Keep an access-restricted backup of both files;
state and saved plans can contain the wake password hash. Do not commit, upload, or share them.
To check for drift from the repo root, use Terraform 1.7 or later and the AWS credentials for
the existing deployment. On the deployment machine a standalone Terraform executable is
available in the local state directory's `bin` folder:

```powershell
$tf = Join-Path $env:LOCALAPPDATA 'VacheID\terraform'
$terraform = Join-Path $tf 'bin\terraform.exe'
& $terraform -chdir=deploy\terraform init "-backend-config=path=$tf\terraform.tfstate"
& $terraform -chdir=deploy\terraform plan "-var-file=$tf\production.tfvars.json"
```

For first-time adoption, confirm the local inputs identify the existing resources, and apply only
a reviewed plan with imports and **zero adds, changes, or destroys**. After adoption, keep
`TERRAFORM_MANAGED=1` in `deploy\.env` to disable the old infrastructure-changing commands
(`setup`, `dns`, `remove`). `start`, `stop`, `boost`, `deploy`, `wake`, and herd transfers remain
operator commands. Review Terraform plans separately from app releases.

The app asks for a password whenever `VACHE_ID_PASSWORD` is set; without it (the default)
it opens directly as before.

## First run

1. Open **Troupeau → Recenser**. If no model is installed, choose **Installer DINOv2** there. The
   weights (about 88 MB) download once; DINOv2 separates coat patterns without training. The
   cow detector (Faster R-CNN MobileNetV3, about 74 MB) also downloads on first use. You can
   choose a different model in **Modèles**, or use **Ajouter une vache** to create a record and
   add that cow's media manually without a recognition model.
2. In **Troupeau**, tap **Recenser**, then **Choisir des vidéos ou des photos**. Film the herd with
   the phone (walk along the cows, keeping them whole in frame, from the side and fairly close,
   and film their heads at the feed barrier too). Each cow is named by her ear tag when the same
   herd number is read on two of her views and no other herd number is, or by her coat when the
   model clearly recognizes her; her best views then join her photos. Every other cow waits in
   **À identifier** with her best views, the closest herd cows and any tag reading (so does a cow whose
   tag and coat clearly name two different cows): tap the right
   cow, type her number (a new number creates her record), or choose **Nouvelle vache sans
   numéro**. Tap a view first to leave it out (another cow caught by mistake). Two different herd
   tags read on one cow also send her there: the census probably followed two cows as one. A cow
   seen in several clips waits only once; badly seen cows are left out. Clips are read over their
   whole length, up to 3 frames per second (the sharpest of each slice) and 60 frames at most.
   Move slowly in good light: cows are found on frames reduced to 1280 px, but each cow is cut
   from the full-resolution frame (up to 1280 px per crop), so 4K clips give sharper herd photos
   (and more readable tags) than 1080p ones, especially for cows far from the camera. On a cow's
   page, **⋯ → Fusionner avec…** merges duplicates and **Déplacer…** on a photo moves it to the right
   cow (or to a new cow without number); on a phone, tap **Gérer les photos** first (photos flagged
   by the herd check show it directly). Merge duplicates before training: a cow recorded twice
   teaches the model to tell it apart from itself.

   Ear tags are read on the server with PaddleOCR's PP-OCRv4 text models, downloaded once (about
   15 MB, from a pinned RapidOCR release checked against its SHA-256) and run with ONNX Runtime:
   about half a second per view read (on a cow's sharpest views, 8 at most, stopping after 4 in a
   row show no number), and about 100 MB of memory. A reading is only a
   hint (a blurred 7 reads as a 2, a cut tag as a part of its number), so a single reading, or one
   on a crowded view where a neighbour's tag may show, only suggests a cow. Without internet on the
   first census, tags are simply not read.

   On a cow's page, **Ajouter des photos ou une vidéo** adds media by hand. Clips add about one
   frame per second (up to 30 per clip), with a progress line while each clip is read. Exact
   duplicate images are skipped. Photos are re-encoded without metadata and stored in
   `data\library`. Each photo keeps the box of its largest cow, so add captures where the cow
   is alone or clearly the biggest. The page shows how many days of photos she has, how many
   from the front and from the side, and what to film next.

   The left and right flanks of a cow are two different coats. On a photo from the side, tap
   **← Tête** when her head points to the left of the picture (left flank) or **Tête →** when it
   points to the right (right flank), on her page or in **À identifier**. The app then asks for the
   flank it lacks; **côté à préciser** counts the photos not told yet. This guides what to film; it
   does not change how cows are named.

   Each photo keeps the day it was taken, which decides what counts as another day. In order: the
   date typed in **Filmé le** (census), the photo's EXIF or the clip's own date, today for the
   app's camera, then the file's date or the upload day. The last two are marked **date estimée**:
   she was filmed that day at the latest, so they only count as another day before a known, later
   one. Photos added before days were kept have their upload day, estimated.

   **À filmer** lists every cow whose photos lack something, most urgent first: no or few
   photos, a single day (one light, one pose), never seen from the side or from the front, one flank missing, mostly
   small or distant views, or photos set aside. **Qualité du troupeau → Vérifier** compares the
   photos with the model: photos that look more like another cow than like her own other photos
   (often a photo filed under the wrong cow), and photos where no cow was found (the whole
   picture, background included, then stands for the cow).
3. The default model's threshold calibrates itself (see How a decision is made). Until the herd
   has photos of the same cows on different days, it keeps the threshold it has (0.60 for a
   model never calibrated): **Modèles** shows what is missing.
4. **Identifier → Photo ou vidéo.** Drop a photo or clip. Confirm each named cow with one tap, or
   say who an unknown one is: her views join her record right away. Check the ear tag first; the
   herd is the ground truth.
5. **Entraînement** once you have several photos per cow. Start with **Derniers blocs**, a learning
   rate of 1e-4 and 6–10 epochs. The run keeps the epoch with the best held-out results,
   stops early once 3 epochs in a row bring no progress (**Patience**, under **Avancé**),
   saves it as a new model and sets its threshold from the held-out photos. Once 30 photos have
   been confirmed since the default model was made (answers in Identifier or **À identifier**, and
   cows named by their tag), **Entraînement** suggests retraining it with one button, and the
   navigation bar on the PC shows **Réentraînement conseillé**. Nothing is trained without asking,
   and the new model only becomes the default when you choose it in **Modèles**.

## How a decision is made

A COCO-pretrained Faster R-CNN first boxes every cow in the image (up to 10). COCO often
labels cows seen from above or very close as another animal, so every animal class
counts, and overlapping or nested boxes are dropped. If no cow is found, the whole image
is used. Herd photos are cropped the same way, so queries and gallery look alike; models
trained before this change saw whole images and should be retrained on the crops.

Each cow crop is resized to 224 × 224 and turned into a 512-number feature vector
(*embedding*) with length 1. The similarity between two captures is the dot product of
their embeddings (cosine similarity): the sum of the "Accord" (agreement) row in the
fingerprint comparison in **Photo ou vidéo**, which can also sort features by contribution and
show each feature's values on hover.
A cow's score is the mean of her two most similar herd photos (her only one when she has a
single photo), so that one photo of the wrong cow cannot name a cow on its own. In clips, each
box continues a cow seen in the previous frames when the embeddings match (0.85 or more, a
fixed bar that does not move with the decision threshold), or when the boxes overlap and the
appearance does not clearly contradict it; when in doubt a new cow starts, because
merging two cows would corrupt both identities. Each cow's embeddings are averaged over
its good views only: views where the cow is cut off in a corner, covers less than 5% of
the image or is detected with a score below 0.6 are tracked but left out. The closest cow
is named when its score reaches the model's threshold, leads the runner-up by the
margin (0.05 by default; on the herd photos every wrong answer led by 0.036 or less), and
the herd has photos of her from the same side: a cow seen from the front (a box narrower than
1.25 times its height: the head at the feed barrier) is only named if the herd has front views
of her, a cow seen from the side only if it has side views. A face and a flank share nothing a
model could compare. Below the threshold the cow is reported as unknown; above it with a smaller
lead or from a side never seen, as uncertain, and the app asks who she is.

After each change to the herd (a census, an answer, a photo moved or deleted), the server
recalibrates the default model in the background. It first sets aside the census views that fit
far worse than the other views of their cow from the same clip (a neighbour the census took for
her): they stay on her page, marked, and **Garder** brings one back for good. Then it measures
each herd photo against the photos of the same cow surely taken on other days, and against all those
of the other cows except the same clip's, same day included, and sets the threshold
that names at most 5% of unknown cows (see Reading the numbers honestly), once it has 20 such
photos of 3 cows or more; fewer would give a threshold more random than the one in place. A
threshold set by hand (in **Modèles** or **Réglages experts**) stays until **Revenir au
calibrage automatique**.

For the highest accuracy, enroll herd photos taken from the same viewpoint as the camera
you test with (a top-down pen photo and a head-on view at the feeding barrier share
little), on several days, then retrain on them.

The server runs the detector and the models with [ONNX Runtime](https://onnxruntime.ai), from
the same ONNX exports as the phone: about 0.2 s per frame for detection on two CPU cores, three
times faster than PyTorch, and about 1.5 times faster for embeddings. A model is exported in
the background when it is added or trained (and at startup for the default model, a minute
or so the first time); PyTorch serves it until then, with the same embeddings within 0.001.
Dropped clips are analyzed after the fact
(about one frame per second, 20 at most). **En direct** analyzes the camera as fast as the
computer allows instead, frame after frame, with the same detection, tracking and decision.

## Where data is stored

Everything lives in the library folder (`data\library` by default, or `--data`):

- `library.sqlite3`: cows (an unnamed cow has a NULL number until it gets one), photos
  (with the cow's `box` in pixels, found once by the
  detector; photos saved by a census or a test are already cropped to their cow; `origin` tells how
  each joined: by hand, by a census that recognized her, confirmed by you, or by her ear tag;
  `set_aside` marks photos left out of recognition; `captured_on` is the day it was taken,
  `captured_known` whether that day is sure, `side` the flank it shows), models (with their threshold, metrics and
  latest calibration) and the
  `embeddings` table. Each herd photo's embedding is computed once per model and cached
  there as a 512 × float32 BLOB (2,048 bytes), keyed by `model_id` and `photo_id`.
  Embeddings are removed with their photo or model. The `pending` and `pending_views` tables
  hold the cows waiting in **À identifier**, with their tag readings.
- `photos\<id>.jpg` and `photos\<id>_thumb.jpg`: the normalized herd photos.
- `pending\<id>.jpg`: the views of the cows waiting to be identified, removed once answered.
- `models\<id>.pth`: model weights.

The embedding of a capture analyzed in **Photo ou vidéo** is computed in memory and never
saved. The best views of each cow it shows (6 at most) stay in memory for half an hour, until you
say which cow she is. On the phone, the views of a cow you identify are sent to the server, or kept
on the phone (IndexedDB) while the server is out of reach and sent as soon as it answers; the
offline banner counts them. The live stream
is not saved, nor are the crops sent to read ear tags; taking a photo sends that frame for detailed analysis. `tls\cert.pem` and `tls\key.pem`
hold the self-signed certificate used by `--https`.
`ondevice\` holds the ONNX exports of the detector and of each model (run by the server, and
downloaded by phones for on-device analysis), onnxruntime-web and the ear tag reader
(`eartags-<version>`): rebuilt on demand, so it can be deleted and is not copied by
`deploy\aws.ps1 push-data`.

Fine-tuning uses batches of several cows with several photos each and a batch-hard
triplet loss: each photo's least similar same-cow photo must be closer than its most
similar other-cow photo by the margin. Horizontal flips are not used because a mirrored
coat pattern belongs to no real cow.

## Reading the numbers honestly

- **Rank-1** is the share of photos whose own cow scores highest, shown with its 95% confidence
  interval: with a few dozen photos, the true value can be ten points away. **mAP** also rewards
  ranking all of a cow's photos above other cows.
- **Évaluer sur le troupeau** matches each herd photo against the others, but never against
  frames of its own clip (they are near copies), and never uses a fine-tuned model's training
  photos as queries. Photos taken seconds apart but uploaded as separate photos still look
  alike, so the result stays optimistic for them. It scores cows like recognition does (mean of
  their two closest photos), and leaves set-aside photos out. It shows **Autre jour** (her photos of
  other days only: what the next milking looks like) apart from **Même jour** (easier), each with its
  number of photos and cows. The other figures use other days once there are 20 such photos of 3 cows.
- The suggested threshold, and the one the automatic calibration sets, lets through at most 5%
  of unknown cows *with 90% confidence*: on fewer than 45 photos it sits above every unknown-cow
  score, so it starts high and comes down as cows are confirmed on new days.
- The held-out numbers in **Entraînement** use photos (whole clips) the model never trained on,
  but they still come from the same days. For a real estimate, run the benchmark below on
  photos from another day, including cows that are not in the herd.

### Benchmark on photos from another day

```powershell
uv run python -m vache_id.benchmark --queries data\samples\queries --threads 2
```

The query folder has one subfolder per cow: use her ear-tag number for a cow in the herd;
any other subfolder represents a cow outside the herd. Cows are named by the app's own rule (threshold,
margin, side seen). For each model it prints Rank-1,
how many herd cows are named right or wrong, how many strangers are named (with 95% confidence
intervals), and the lowest threshold that names at most 5% of the strangers; `--save-threshold`
saves that threshold to each model, `--json report.json` keeps every query's result. On the
sample queries (16 images of herd cows, 22 of two strangers), every herd-calibrated threshold
named 3 to 5 stranger images; calibrating on the strangers themselves brought it to 1.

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
no build step. Only the tab dock blurs its backdrop; it uses an opaque surface if blur
is unavailable. Pages render without an entrance animation, thumbnails decode
asynchronously, and the illustrated model guide is rendered when opened.

Vache ID started as a fork of the HSWT Grünschwaige Research Farm cow
re-identification project.
