# Database Setup — Supabase (Free)

App bina database ke bhi chalti hai (local temporary mode). Records ko
hamesha ke liye save karne ke liye ek baar ye setup karna hai. Kharcha: ₹0
(Supabase free tier, pilot ke liye kaafi hai).

## Step 1 — Supabase project banao

1. https://supabase.com par jao, GitHub se sign in karo.
2. **New project** dabao. Naam: `industrial-defect-detection`.
   Database password kuch mazboot rakho aur kahin note kar lo.
   Region: **Mumbai (ap-south-1)** chuno (India ke paas, tez chalega).
3. Project banne mein 1–2 minute lagega.

## Step 2 — Table banao

1. Left menu mein **SQL Editor** kholo, **New query**.
2. Neeche wala SQL paste karke **Run** dabao:

```sql
create table if not exists public.inspections (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  karkhana text default '',
  source text default '',
  filename text default '',
  verdict text default '',
  defect_type text default '',
  confidence double precision,
  mode text default '',
  category text default '',
  category_confidence double precision,
  detection_score double precision,
  detection_reason text default '',
  probabilities text default '',
  note text default '',
  thumbnail_b64 text default ''
);

-- Agar table pehle se bani hui hai to sirf ye chalao (purane record bache rahenge):
alter table public.inspections add column if not exists category text default '';
alter table public.inspections add column if not exists category_confidence double precision;
alter table public.inspections add column if not exists detection_score double precision;
alter table public.inspections add column if not exists detection_reason text default '';
alter table public.inspections add column if not exists probabilities text default '';
alter table public.inspections add column if not exists note text default '';
alter table public.inspections add column if not exists thumbnail_b64 text default '';

-- Table ko public access se band rakho. App server-side secret key se
-- likhti hai, isliye public policy ki zaroorat nahi hai.
alter table public.inspections enable row level security;
```

3. "Success" aana chahiye. Left menu **Table Editor** mein `inspections`
   table dikhegi.

## Step 3 — URL aur key copy karo

1. Left menu neeche **Project Settings** (gear icon) → **API**.
2. **Project URL** copy karo (aisa dikhega: `https://abcdefgh.supabase.co`).
3. **Project API keys** mein **`service_role`** wali key copy karo.
   - Ye key secret hai. GitHub par, code mein, ya kisi ko mat bhejo.
   - Sirf Streamlit ke Secrets box mein dalegi (Step 4). Streamlit app
     server par chalti hai, isliye ye key visitor ke browser ko nahi jaati.

## Step 4 — Streamlit mein secrets daalo

1. Apni live app kholo → neeche **Manage app** → **Settings** → **Secrets**.
2. Ye do line paste karo (apni asal URL/key ke saath):

```toml
SUPABASE_URL = "https://abcdefgh.supabase.co"
SUPABASE_KEY = "yahan-service-role-key-paste-karo"
```

3. **Save** dabao. App khud reboot hogi.
4. App ke upar line badal jayegi: "🗄️ Database: Supabase connected".
   Camera se ek photo check karo, phir Supabase **Table Editor →
   inspections** mein woh record dikhna chahiye. Bas, ho gaya.

## Local computer par test karna ho to

App folder mein `.streamlit/secrets.toml` file banao, usme wahi do line
daalo, aur is file ko kabhi GitHub par upload mat karo. Ya terminal mein:

```bash
export SUPABASE_URL="https://abcdefgh.supabase.co"
export SUPABASE_KEY="..."
```

## Dhyaan do

- Free tier mein project lagbhag 1 hafte bina use ke pause ho sakta hai.
  Pause ho jaye to Supabase dashboard se **Restore** daba dena, data
  delete nahi hota. App tab tak local mode mein record rakhti rahegi aur
  warning dikhayegi.
- Har capture save hota hai, RETAKE bhi: verdict, defect, confidence,
  category, detection score/reason, sab probabilities aur chhoti photo
  thumbnail (thumbnail_b64). Report ke PASS/REVIEW/FAIL hisaab mein
  RETAKE nahi gina jata, wo alag dikhta hai.
- Key kabhi leak ho jaye to Supabase Settings → API se key reset kar
  ke nayi key Secrets mein daal dena.
