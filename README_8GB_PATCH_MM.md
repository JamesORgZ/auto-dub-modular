# Auto-Dub Modular — 3060 Ti 8GB / Single-PC Patch (Pip, 2026-12-03)

မူရင်း `auto_dub_modular_web_liquid_v2` ကို James ရဲ့ PC (RTX 3060 Ti 8GB,
PC တစ်လုံးတည်း, server = လက်ရှိ gpu_server) နဲ့ ကိုက်အောင် ပြင်ထားတာ။
မူရင်း feature အကုန် (Web Studio, Blur, Resume, Final MP4 Render) အတိုင်းပဲ။

## ပြင်ထားတာတွေ

1. **CPU thread cap (အရေးကြီးဆုံး)** — `dub_all.py` ထိပ်ဆုံးမှာ thread pool
   တွေကို 4 ခု ကန့်သတ်ထားတယ်။ Cap မရှိရင် ဒီ PC က အရင်ကလို power
   ပြတ်နိုင်တယ် (Kernel-Power 41, 3 ကြိမ် ဖြစ်ဖူးတယ်)။
2. **TTS timeout 180s → 600s + retry seed ပြောင်း** — နှေးတဲ့ လိုင်း
   (3060 Ti မှာ တစ်လိုင်း ~7.5 မိနစ် ကြာနိုင်တယ်) ကို server က
   ထုတ်နေတုန်း client က လက်မလွှတ်တော့ဘူး၊ Edge-TTS fallback
   အလွယ်တကူ မကျတော့ဘူး။ Payload က မူရင်းနဲ့ byte ချင်း တူကြောင်း
   စစ်ပြီးသား။
3. **GPU server URL** — မူရင်း LAN IP (192.168.31.212) ကို
   `http://127.0.0.1:8000` ပြောင်းထားတယ် (PC တစ်လုံးတည်း သုံးဖို့)။
   `dub_config.json` + `dub_modules/config.py` နှစ်ခုလုံး။
4. GPU server အသစ် မလိုဘူး — လက်ရှိ gpu_server (LoRA fix ပါပြီး) နဲ့
   endpoint အကုန် ကိုက်တယ် (/health, /free_vram, /transcribe_zh,
   /analyze_vocals, /tts_voxcpm)။

## Install လုပ်နည်း (Single-PC)

1. ဒီ zip ကို **folder အသစ်** မှာ ဖြည်ပါ (ဥပမာ
   `C:\Users\James\Downloads\auto_dub_modular`) — လက်ရှိ tool folder
   ပေါ် overwrite မလုပ်ပါနဲ့ (အရင် tool က fallback အဖြစ် ကျန်နေမယ်)။
2. `install.bat` run ပါ — ကိုယ်ပိုင် Python 3.11 venv ဆောက်ပေးမယ်
   (ကြာနိုင်တယ်, install_report.txt မှာ မှတ်တမ်း ကျန်မယ်)။
3. အရင် tool က `voice_refs` folder ထဲက အသံ file တွေကို ဒီ folder
   အသစ်ရဲ့ `voice_refs` ထဲ copy ထည့်ပါ။
4. GPU server ကို အရင် tool က ပုံမှန် အတိုင်း အရင် ဖွင့်ထားပါ။
5. Video အတို တစ်ခုနဲ့ အရင် စမ်းပါ — `run_web_app.bat`
   (Web Studio, port 7860) သို့ `run_dub.bat` (console)။
6. အဆင်ပြေမှ video အရှည်တွေ စ run ပါ။

## မှတ်ချက်

- Gemini က သူတို့ ဒီဇိုင်းအတိုင်း Guest session (login မလို)။
- `voxcpm_steps` က မူရင်းအတိုင်း 15 ပဲ ထားထားတယ် — 10 လျှော့ချင်ရင်
  `dub_config.json` မှာ ပြင်လို့ ရတယ်။
- ပြဿနာ ရှိရင် အရင် tool (v40) က အရင်အတိုင်း အလုပ်လုပ်နေဆဲ။
