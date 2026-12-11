# StyleSync — AI Wardrobe & Stylist

> A digital wardrobe with its own AI stylist. Upload the clothes, watches and perfumes you own, and StyleSync recognises every piece, builds weather-aware outfits only from your wardrobe, dresses a 360° 3D model that looks like you, learns your taste from every like and wear, and tells you which haircut and beard suit your face. Runs on a laptop with nothing but Node.js, and comes with an Android app.

![StyleSync home screen](docs/screenshots/dashboard.png)

---

## 🌟 Key Features

### 1. 👕 Smart Wardrobe & Photo Recognition
- **Bulk Photo Upload**: Add many photos at once from your computer or phone camera.
- **Automatic Tagging**: Every piece is cut out from its background and tagged with its **type** (79 types, from t-shirts and kurtas to sherwanis, sarees, watches and bags), its **pattern** and the colours of the **cloth only**, never skin or background.
- **Outfit Photo Splitting**: A photo of someone wearing a t-shirt, jeans and sneakers becomes **three separate wardrobe items**, each with its own cut-out. Flat lays and product groups are split the same way.
- **Detect Again**: Re-reads a photo that was tagged wrongly. The item becomes the photo's main piece, and anything else found is kept as its own item.
- **Remembers Corrections**: Every fix you make is remembered for similar photos.
- **Quick Add**: One-tap basics for clothes without a photo.

---

### 2. ✨ AI Stylist
- **Context-Aware Looks**: Pick an occasion (college, office, interview, date, party, wedding, festive, gym, travel…), **day or evening**, any day up to a week ahead, and a city.
- **Built Only From Your Wardrobe**: Every valid combination is scored for **colour harmony, occasion, live weather, formality, style and freshness**, then ranked by your personal taste model.
- **Complete Styling**: Each look comes with the right **watch**, a **perfume** with how many sprays, and **how to style your hair and beard** at their current length.
- **Explained**: Every look shows a match score and why it works.
- **Works Offline**: With a Gemini key, Gemini re-ranks the top looks and writes the explanation. Without one, a local stylist writes the same structure from the scores.

---

### 3. 🧠 Personal Taste Model
- **One Model Per User**: A taste model over 18 outfit features that starts from the stylist's rules.
- **Learns From Every Tap**: **Love it**, **Not me**, **Save** and **Wore it** are all training signals, so rankings move towards your taste.
- **Transparent**: The **Insights** page shows what your model has learned about you.

---

### 4. 🧍 My Model — 360° 3D Avatar
- **Looks Like You**: 30 skin tones, height, weight and build, 8 face shapes, 91 haircuts, 39 beard styles plus clean-shaven, fades and 16 hair colours.
- **Real 3D Garments**: Collars, sleeves, cuffs, pockets and folds.
- **Your Actual Clothes**: Items added from a photo wear **the photo itself**, so prints and fabrics look like yours. Shoes show their real side view and watches their real dial.
- **Everywhere**: Every recommendation, saved look, planner day, try-on and share link is shown on your model.

![The 3D model in looks for college, an interview, a wedding and a festival](docs/screenshots/3d-model-looks.png)

---

### 5. 🪞 Try-On Studio
- **3D Try-On**: Mix any top, bottom, layer, shoes, watch, perfume and accessories on your model with a **live style score** and its breakdown. Works fully offline, no key needed.
- **Photo Try-On (optional)**: Puts the outfit on your own photo or a model photo using Gemini's image model. Needs a Gemini key **with billing turned on**, because Google's free tier doesn't include image generation. The app tells you when billing is missing.

---

### 6. 💇 Hair & Beard Advisor
- **Private Face Scan**: MediaPipe finds 478 face landmarks **on your device** to classify your face shape and skin undertone. The photo never leaves the device.
- **Ranked Styles**: 91 haircuts and 39 beard styles ranked for your face, with one of 10 hair fades and 4 beard fades suggested.
- **Length-Aware**: Marks what you can get **today** at your current length and how many weeks the rest need to grow.
- **Barber Script**: Exactly what to ask your barber, plus length sliders to preview longer or shorter hair and beard on your model.
- **Hair Preview (optional)**: With a billed Gemini key, see a chosen cut on your own selfie.

---

### 7. ⌚ Watches & 🌸 Perfumes
- **Watches**: Type, case metal, strap and dial, and the stylist picks the one that suits each look.
- **Perfume Catalogue**: Choose from **166 perfumes and attars**, or add your own with top, heart and base notes.
- **Notes-Based Profiles**: Family, strength, seasons, occasions and time of day are worked out from **333 known notes**, so the stylist picks the right scent for the weather and occasion.

---

### 8. 📅 Planner, Insights & Sharing
- **Week Planner**: Auto-plans 7 days against the forecast and logs what you actually wore, so looks don't repeat.
- **Insights**: Cost per wear, pieces you never wear, your colour palette, closet gaps as a shopping list, and the colours and metals that flatter your undertone.
- **Share Links**: A public, read-only page of any saved look on your model.

---

### 9. 🔐 Accounts & Apps
- **Verified Sign-Up**: 6-digit email codes, password reset by code, attempt limits and resend timers, plus **Continue with Google**.
- **Demo Accounts**: Male and female demo accounts with full starter wardrobes.
- **Android App & PWA**: A native Android app with camera, location and Google sign-in, and an installable PWA.
- **Live Weather**: A 7-day forecast from Open-Meteo, no key needed. Light and dark themes.

---

## 📸 Screenshots

| AI Stylist | Try-On Studio |
| :---: | :---: |
| ![AI stylist](docs/screenshots/stylist.png) | ![Try-On Studio](docs/screenshots/try-on.png) |
| **Wardrobe** | **Hair & Beard** |
| ![Wardrobe](docs/screenshots/wardrobe.png) | ![Hair & Beard advisor](docs/screenshots/hair-and-beard.png) |
| **Planner** | **Insights** |
| ![Week planner](docs/screenshots/planner.png) | ![Insights](docs/screenshots/insights.png) |

**One outfit photo becomes three wardrobe items:**

![An outfit photo split into jeans, t-shirt and sneakers](docs/screenshots/outfit-detection.png)

<p>
  <img src="docs/screenshots/mobile-home.png" alt="StyleSync home on a phone" width="260" />
  &nbsp;
  <img src="docs/screenshots/mobile-stylist.png" alt="AI stylist on a phone" width="260" />
</p>

---

## 🧠 How It Works

```mermaid
flowchart LR
  subgraph Clients
    W[Web app / PWA<br/>React + Three.js]
    A[Android app<br/>Capacitor]
  end
  subgraph API[Node.js API · Express]
    R[Routes: auth, clothes, outfits,<br/>planner, insights, try-on, grooming]
    V[Vision pipeline<br/>FashionSigLIP · SegFormer · ORMBG]
    E[Recommendation engine<br/>rules + taste model]
  end
  W -- cookie --> R
  A -- Bearer token --> R
  R --> V
  R --> E
  R --> DB[(MongoDB or<br/>local JSON store)]
  R --> IMG[(Photos: disk<br/>or Cloudinary)]
  E -. optional .-> G[Google Gemini]
  R --> WX[Open-Meteo weather]
```

### 🤖 AI Models

| Job | Model | Runs on |
| :--- | :--- | :--- |
| Garment type, pattern, style, watch details | [Marqo-FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP) | API server (ONNX, CPU) |
| Cloth pixels & splitting outfit photos | [SegFormer-B2 clothes](https://huggingface.co/Xenova/segformer_b2_clothes) | API server |
| Background removal | [ORMBG](https://huggingface.co/onnx-community/ormbg-ONNX) | API server |
| Face shape & undertone | MediaPipe Face Landmarker + StyleSync's own classifier | Browser or phone |
| Your taste | StyleSync's own logistic-regression model | API server |
| Stylist write-ups, photo tagging fallback *(optional)* | Gemini 3.6 Flash, falling back to other Gemini models when busy | Google |
| Photo try-on, hair preview *(optional)* | Gemini 3.1 Flash-Lite Image | Google (needs billing) |

- The three vision models download once (about 450 MB) on the first photo upload, need about 1.5 GB of memory and no GPU.
- If they are switched off or fail, Gemini (when configured) or basic colour detection takes over, so uploads never fail.

### 🛠️ Tech Stack

| Layer | Stack |
| :--- | :--- |
| Client | React 19, Vite, Tailwind CSS v4, shadcn/ui, React Router, Three.js + React Three Fiber, MediaPipe Tasks Vision, vite-plugin-pwa |
| Android | Capacitor 8 |
| API | Node.js 20.19+, Express 5, JWT, multer + sharp, nodemailer |
| Vision | `@huggingface/transformers` on ONNX Runtime |
| Data | MongoDB, or a zero-setup JSON file store with the same API |
| Optional services | Google Gemini, Cloudinary, SMTP email, Google OAuth, OpenWeather |

---

## 🚀 Setup & Installation

### 1. Install Node.js
Install **Node.js 20.19+ or 22.12+** (the LTS from [nodejs.org](https://nodejs.org)). You also need about 1.5 GB of free memory for the clothing models.

### 2. Get the Code
```bash
git clone <repository-url> StyleSync
cd StyleSync
```
*(Using a zip instead? Extract it outside OneDrive and open the folder that contains `package.json`.)*

### 3. Install & Run
```bash
npm run setup   # installs the root, server and client dependencies
npm run dev     # starts the API (port 43118) and the web app (port 43117)
```
Open **http://localhost:43117**. The first photo upload downloads the vision models, which takes a minute or two.

### 4. Production Mode
```bash
npm run build   # builds the web app into client/dist
npm start       # serves the API and the built app together on port 43118
```

### 📜 Scripts

| Command | What it does |
| :--- | :--- |
| `npm run setup` | Checks the Node version and installs all dependencies |
| `npm run dev` | API and web app with hot reload |
| `npm run build` | Production build of the web app |
| `npm start` | API plus the built app on one port |
| `npm test` | Server test suite |
| `npm run android` | Builds `StyleSync-Android.apk` (needs the Android SDK) |
| `npm run reset-data` | Deletes the local database, photos and downloaded models |

---

## 📖 How to Use

1. **Explore**: Click **Male demo** or **Female demo** for a full wardrobe, or **Build my wardrobe** to create an account. Until email is set up, sign-up codes are printed in the terminal on a `[mail]` line.
2. **Shape Your Model**: Set your city, then make **My Model** look like you.
3. **Add Your Wardrobe**: Open **Add to wardrobe** and upload photos, pick perfumes from the catalogue, or quick-add basics. Fix anything that was read wrongly in one tap.
4. **Get Styled**: Open **AI Stylist**, choose an occasion and tap **Love it** or **Not me** to train your taste model.
5. **Try It On**: In **Try-On**, swap pieces on your model and watch the style score change.
6. **Find Your Cut**: In **Hair & Beard**, set your current lengths, then scan your face with **Use camera** or **Upload selfie**.
7. **Plan & Share**: Auto-plan the week in **Planner**, check **Insights**, and share a saved look with a link.

---

## 📱 Android App

`StyleSync-Android.apk` contains the full interface and connects to any StyleSync server.

1. Copy the APK to your phone and open it. Allow installs from that source, and tap **More details → Install anyway** if Play Protect warns about an unknown app.
2. On the **Connect** screen, enter the server address:
   - a computer on the same Wi-Fi: `http://<computer-ip>:43118` (run `npm run dev`, or `npm run build && npm start`);
   - an online server: its `https://` address.
3. Sign in. Camera uploads, the face scan, the 3D model and Google sign-in (online servers) all work in the app.

To build the APK yourself, install Android Studio once (for the SDK) and run `npm run android`.

---

## ⚙️ Configuration

Everything works without configuration. To change something, copy `server/.env.example` to `server/.env` and set what you need. **My Model & profile → Services** in the app shows which services are active.

| Variable | Purpose |
| :--- | :--- |
| `PORT`, `WEB_PORT` | API port (default 43118) and development web port (default 43117) |
| `GEMINI_API_KEY` | Gemini stylist write-ups, photo tagging fallback, photo try-on and hair preview |
| `GEMINI_MODEL`, `GEMINI_IMAGE_MODEL` | Override the Gemini models (defaults `gemini-3.6-flash`, `gemini-3.1-flash-lite-image`) |
| `VISION_MODELS` | `off` disables the in-process clothing models on small servers |
| `MONGODB_URI` | Use MongoDB instead of the local JSON store |
| `JWT_SECRET` | Fixed session secret (generated into `server/data/.jwt-secret` when unset) |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `MAIL_FROM` | Email delivery for sign-up and password-reset codes |
| `EMAIL_VERIFICATION` | `off` skips email codes |
| `GOOGLE_CLIENT_ID` | Enables **Continue with Google** (web OAuth client ID) |
| `CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, `CLOUDINARY_API_SECRET` | Store photos on Cloudinary instead of `server/uploads/` |
| `DATA_DIR`, `UPLOADS_DIR` | Where the JSON store, models and photos are kept |
| `OPENWEATHER_API_KEY` | Use OpenWeather instead of Open-Meteo |

### 🔑 Gemini
Get a key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey) and set `GEMINI_API_KEY`. Stylist write-ups and photo tagging work on the free tier. Photo try-on and hair preview need billing on the key. When a model is busy or out of quota, StyleSync moves to the next Gemini model and then to its own models, so nothing breaks.

### ✉️ Email Codes With Gmail
Turn on 2-Step Verification, create an [App password](https://myaccount.google.com/apppasswords), then set:
```
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=yourname@gmail.com
SMTP_PASS=your-16-letter-app-password
MAIL_FROM=StyleSync <yourname@gmail.com>
```
Any SMTP provider works. Codes expire after 10 minutes, allow 5 tries and can be re-sent every 30 seconds.

### 🔵 Continue With Google
1. In [Google Cloud Console → Credentials](https://console.cloud.google.com/apis/credentials), configure the consent screen (External) and add test users while it is in Testing.
2. Create an **OAuth client ID** of type **Web application** and add every address you open StyleSync on to **Authorised JavaScript origins** (for example `http://localhost:43117`, `http://localhost:43118` and your `https://` address).
3. Set `GOOGLE_CLIENT_ID` and restart.

---

## ☁️ Deployment

StyleSync runs anywhere Node.js runs. For a public deployment:
- set `MONGODB_URI` (for example a free MongoDB Atlas cluster), because most free hosts wipe their disk on restart;
- set `CLOUDINARY_*` or mount a persistent disk (`DATA_DIR`, `UPLOADS_DIR`) for photos;
- set `JWT_SECRET`, email settings and, optionally, `GOOGLE_CLIENT_ID` and `GEMINI_API_KEY`;
- build with `npm run setup && npm run build` and start with `npm start`.

The in-process vision models need about 1.5 GB of memory, which rules out most free tiers. **[MOVING_SERVER_ONLINE.txt](MOVING_SERVER_ONLINE.txt)** compares free and paid hosting with prices and has step-by-step guides for a VM or VPS, Render, Railway and Google Cloud Run.

> **Free hosting:** **StyleSync Lite**, a companion edition in its own repository, uses Gemini for photo recognition instead of the local models, so the whole app fits on Render's free 512 MB instance with a one-click blueprint. The Android app works with it too.

---

## 🔌 API Overview

All routes are under `/api` and return JSON. The web app authenticates with an http-only cookie and the Android app with `Authorization: Bearer`.

| Area | Routes |
| :--- | :--- |
| Status & weather | `GET /status`, `GET /weather`, `GET /forecast`, `GET /cities` |
| Auth | `POST /auth/signup`, `/verify-email`, `/resend-code`, `/login`, `/forgot`, `/reset`, `/google`, `/demo`, `/logout`, `/app-handoff`, `/app-exchange`; `GET /auth/me`, `/auth/options`; `PATCH /auth/profile`; `PUT /auth/avatar`, `/auth/grooming`; `POST`/`DELETE /auth/starter` |
| Wardrobe | `GET /clothes`, `GET /clothes/:id`, `POST /clothes/upload`, `POST /clothes`, `PATCH /clothes/:id`, `POST /clothes/:id/redetect`, `POST /clothes/:id/wear`, `DELETE /clothes/:id` |
| Outfits | `GET /outfits/recommend`, `POST /outfits/evaluate`, `POST /outfits/feedback`, `GET`/`POST /outfits`, `DELETE /outfits/:id`, `POST`/`DELETE /outfits/:id/share`, `POST /outfits/:id/wear` |
| Planner | `GET /planner`, `PUT /planner/:date`, `POST /planner/:date/auto`, `POST /planner/:date/worn`, `DELETE /planner/:date` |
| Insights | `GET /insights` |
| Try-on | `GET /tryon/status`, `POST`/`DELETE /tryon/model-photo`, `POST /tryon/photo`, `POST /tryon/hair` |
| Grooming | `GET /grooming/recommendations`, `POST /grooming/ai-analyze` |
| Sharing | `GET /share/:shareId` (public) |

---

## 📁 Repository Structure

```text
StyleSync/
├── client/                    # React web app
│   ├── src/pages/             # Home, Wardrobe, AI Stylist, Try-On, Hair & Beard, Planner, Insights…
│   ├── src/components/        # UI components, the 3D model and the face scan
│   └── android/               # Capacitor Android project
├── server/
│   ├── src/routes/            # REST endpoints
│   ├── src/engine/            # Outfit scoring, colour harmony, taste model, watch & perfume pairing
│   ├── src/vision/            # FashionSigLIP, SegFormer and ORMBG pipelines
│   ├── src/lib/               # Images, Gemini, mail, perfume profiles, auth
│   ├── src/services/          # Weather & forecast, starter wardrobes
│   ├── src/catalog/           # Demo and starter wardrobe data
│   ├── src/db/                # MongoDB and the JSON store with Mongo-style queries
│   ├── test/                  # Automated tests
│   └── .env.example           # Every optional setting, documented
├── shared/                    # Garment taxonomy, colour science, grooming catalogue, perfumes
├── scripts/                   # Setup check and Android build helpers
├── docs/screenshots/          # Images used in this README
├── StyleSync-Android.apk      # Ready-to-install Android app
├── MOVING_SERVER_ONLINE.txt   # Hosting guide with free and paid options
└── package.json               # Root scripts (setup, dev, build, start, test, android)
```

---

## 🧪 Testing

```bash
npm test
```
30 tests cover the outfit engine (occasions, weather, diversity, colour harmony, undertone), the taste model, the face-shape classifier and grooming rules, perfume profiles and pairing, the JSON store's query engine, and authentication (email codes, password reset, Google sign-in and the app hand-off).

---

## 🩺 Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `npm` not found | Install Node.js, then open a new terminal. |
| `StyleSync needs Node.js 20.19+ or 22.12+` | Install the current LTS from nodejs.org. |
| `EPERM` or `EBUSY` during setup on Windows | Move the folder out of OneDrive (for example to `C:\Projects\StyleSync`) and run `npm run setup` again. |
| PowerShell blocks scripts | Use Command Prompt, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| Port already in use | Close the other StyleSync terminal, or set `PORT` and `WEB_PORT` in `server/.env`. |
| Port 43118 says "This is the StyleSync API" | In development, open port 43117 instead. |
| No sign-up code arrives | Without SMTP, codes are printed on a `[mail]` line in the terminal. With Gmail, use an App password. |
| Google says `origin_mismatch` | Add the exact address from the address bar to the OAuth client's authorised origins. |
| The Android app can't connect | Use the computer's Wi-Fi IP with port 43118, keep both devices on the same network (public Wi-Fi often isolates devices), and allow Node.js through the firewall. |
| First upload is slow | The vision models download once (about 450 MB). |
| Camera doesn't start | Browsers only allow the camera on `localhost` or `https://`. Use **Upload selfie**, or the Android app. |
| 3D model is blank | Turn on hardware acceleration in the browser so WebGL works. |
| Photo try-on says it needs billing | Image generation isn't on Gemini's free tier; turn on billing for the key. The 3D try-on works without it. |
| Start from scratch | `npm run reset-data` deletes all local accounts, clothes and photos. |

---

## 🛡️ Privacy & Security

- **Your Photos Stay Local**: Clothing recognition runs on your own server. Photos go to Google only if you add a Gemini key.
- **On-Device Face Scan**: Face landmarks are found in the browser or app; the selfie is never uploaded for the scan.
- **Protected Accounts**: Passwords are hashed with bcrypt, sessions use an http-only cookie (web) or a Bearer token (app), and email codes expire with limited tries.
- **No Secrets in the Code**: API keys and passwords live only in `server/.env`, which is git-ignored. Never commit it; use `server/.env.example` as the template.
- **Perfume Data**: Perfume pyramids in `shared/perfumes.js` are hand-curated from what the brands publish.
