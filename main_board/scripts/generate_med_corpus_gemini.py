"""
150-Topic Ranked Geriatric Clinical Corpus Generator for MediBot.
Cascades across `gemini-3.8-flash` -> `gemini-3.6-flash` -> `gemini-3.5-flash-lite`
with per-model RPM pacing (5 RPM = 12.5s; 15 RPM = 4.5s), 30-second HTTP timeouts,
checkpoint resume, schema validation, and immediate clean stop if all models are busy.

Usage:
  export GEMINI_API_KEY="your-key"
  python main_board/scripts/generate_med_corpus_gemini.py --limit 150
"""

import argparse
from dataclasses import dataclass
import os
import re
import sys
import time
from typing import Dict, Tuple

CORPUS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "rag_corpus")
)

MODEL_FALLBACK_CHAIN: Tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)

# Per-model minimum spacing matched to Google AI Studio free-tier RPM caps
MODEL_MIN_INTERVAL_S: Dict[str, float] = {
    "gemini-3.8-flash": 12.5,       # 5 RPM limit -> <= 4.8 RPM
    "gemini-3.6-flash": 12.5,       # 5 RPM limit -> <= 4.8 RPM
    "gemini-3.5-flash-lite": 4.5,   # 15 RPM limit -> <= 13.3 RPM
}
DEFAULT_MIN_INTERVAL_S = 12.5
HTTP_TIMEOUT_MS = 30000             # 30-second hard timeout per API request


@dataclass(frozen=True)
class TopicEntry:
    rank: int
    cond_id: str
    title: str
    category: str
    severity_floor: str  # "CRITICAL" or "ADVISORY"
    clinical_focus: str


# Ranked 150-Condition Geriatric Home-Care Manifest (Ordered by Urgency & Prevalence)
RANKED_150_CLINICAL_MANIFEST: Tuple[TopicEntry, ...] = (
    # --- TIER 1: CRITICAL LIFE-THREATENING EMERGENCIES (Ranks 1-30) ---
    TopicEntry(1, "COND_ACUTE_CHEST_PAIN", "Acute Chest Pain, Pressure, or Suspected Myocardial Infarction", "Cardiovascular", "CRITICAL", "Crushing retrosternal pressure, elephant on chest, radiating to left arm/jaw; sit upright/semi-reclined, no walking"),
    TopicEntry(2, "COND_SHORTNESS_OF_BREATH", "Acute Severe Dyspnea or Respiratory Distress", "Respiratory", "CRITICAL", "Air hunger, gasping, inability to speak full sentences; tripod forward-leaning seated posture, never lie flat"),
    TopicEntry(3, "COND_STROKE_FAST_SIGNS", "Acute Ischemic Stroke or TIA (FAST Presentation)", "Neurological", "CRITICAL", "Facial droop, unilateral arm/leg weakness or numbness, slurred speech; lie on side supported, strictly nothing by mouth (NPO)"),
    TopicEntry(4, "COND_SYNCOPE_FALL_IMPACT", "Syncope, Blackout, or Head Impact After a Fall", "Neurological", "CRITICAL", "Loss of consciousness, waking on floor, head bump; remain flat on floor, elevate legs slightly if no hip pain, never stand quickly"),
    TopicEntry(5, "COND_HYPOGLYCEMIA_LOW_SUGAR", "Acute Diabetic Hypoglycemia (Low Blood Sugar)", "Metabolic", "CRITICAL", "Shaking, cold clammy sweat, confusion, post-insulin weakness; 15g fast sugar (juice/honey/sugar water) if awake, avoid fatty chocolate"),
    TopicEntry(6, "COND_SEVERE_BLEEDING", "Severe Hemorrhage or Deep Laceration on Anticoagulants", "Trauma", "CRITICAL", "Continuous or gushing bleeding soaking cloth, blood thinner risk; direct firm palm pressure with thick towel, never peel soaked cloth off"),
    TopicEntry(7, "COND_CHOKING_AIRWAY", "Acute Foreign Body Airway Obstruction (Choking)", "Respiratory", "CRITICAL", "Food or pill stuck in windpipe, inability to cough/speak; lean forward, forceful coughing or self-abdominal thrust over chair back, no water"),
    TopicEntry(8, "COND_ATYPICAL_SILENT_MI", "Atypical Silent Heart Attack in Older Adults or Diabetics", "Cardiovascular", "CRITICAL", "Sudden unexplained cold sweat, extreme fatigue, nausea, upper back or jaw ache without classic chest pain; immediate rest and alert"),
    TopicEntry(9, "COND_HIP_FRACTURE_POST_FALL", "Suspected Hip or Femoral Neck Fracture After Fall", "Trauma", "CRITICAL", "Severe groin/hip pain after slip, inability to bear weight, leg appears shortened or turned outward; immobilize in place, never lift elder"),
    TopicEntry(10, "COND_ACUTE_DELIRIUM_CONFUSION", "Sudden Acute Delirium or Disorientation (Silent Sepsis/UTI)", "Neurological", "CRITICAL", "Abrupt onset confusion, not recognizing room/time, agitation or lethargy (hallmark of hidden elderly infection/stroke); calm reassurance"),
    TopicEntry(11, "COND_HEAD_TRAUMA_ANTICOAGULANT", "Head Bump or Scalp Injury While Taking Blood Thinners", "Trauma", "CRITICAL", "Any head impact while on warfarin/apixaban/aspirin (delayed subdural bleed risk even without blackout); rest upright, monitor pupils/drowsiness"),
    TopicEntry(12, "COND_HYPERTENSIVE_CRISIS", "Hypertensive Crisis (Severe BP Spike With Symptoms)", "Cardiovascular", "CRITICAL", "Home BP >180/120 accompanied by throbbing headache, chest tightness, blurred vision, or nosebleed; sit quietly, do not double-dose pills"),
    TopicEntry(13, "COND_UPPER_GI_BLEED", "Suspected Upper Gastrointestinal Bleed", "Gastrointestinal", "CRITICAL", "Vomiting dark coffee-ground material or passing black tarry stools with dizziness; sit or lie on side, nothing to eat or drink, no NSAIDs"),
    TopicEntry(14, "COND_PULMONARY_EMBOLISM", "Suspected Acute Pulmonary Embolism", "Respiratory", "CRITICAL", "Sudden sharp chest pain worse on deep breath, rapid heart rate, often with one swollen painful calf; sit upright still"),
    TopicEntry(15, "COND_ACUTE_HEART_FAILURE_FLARE", "Acute Decompensated Heart Failure / Pulmonary Edema", "Cardiovascular", "CRITICAL", "Bubbly wheezing cough, pink frothy sputum, severe breathlessness when lying flat (orthopnea); sit upright with legs dangling over bed edge"),
    TopicEntry(16, "COND_ANAPHYLAXIS_ALLERGY", "Severe Allergic Reaction or Anaphylactic Airway Swelling", "Respiratory", "CRITICAL", "Swelling of lips, tongue, or throat, hives, hoarse voice or wheezing after medication/food/sting; use epinephrine if available, sit upright"),
    TopicEntry(17, "COND_POSTERIOR_STROKE_VERTIGO", "Posterior Circulation Stroke (Central Vertigo & Ataxia)", "Neurological", "CRITICAL", "Sudden violent dizziness with double vision, difficulty swallowing, or inability to sit/walk straight; keep still on sofa/floor"),
    TopicEntry(18, "COND_SEIZURE_CONVULSION", "Acute Seizure or Post-Ictal Confusion in Older Adult", "Neurological", "CRITICAL", "Uncontrolled shaking, stiff limbs, or waking confused with bitten tongue; clear nearby sharp objects, roll gently onto side, nothing in mouth"),
    TopicEntry(19, "COND_HYPERGLYCEMIC_CRISIS", "Severe Hyperglycemia (HHS / DKA Crisis)", "Metabolic", "CRITICAL", "Blood sugar >300 mg/dL, extreme dry mouth, frequent urination, fruity breath, progressive confusion/drowsiness; small sips of plain water if alert"),
    TopicEntry(20, "COND_ABDOMINAL_AORTIC_ANEURYSM", "Suspected Abdominal Aortic Aneurysm or Acute Abdomen", "Cardiovascular", "CRITICAL", "Sudden severe tearing pain in belly radiating straight through to lower back with clammy dizziness; lie still with knees bent"),
    TopicEntry(21, "COND_MALIGNANT_ARRHYTHMIA", "Sustained Racing Palpitations or Ventricular Tachycardia", "Cardiovascular", "CRITICAL", "Heart pounding rapidly/irregularly out of nowhere with lightheadedness or chest flutter; sit or lie down immediately, vagal slow exhale"),
    TopicEntry(22, "COND_SEVERE_PNEUMONIA_HYPOXIA", "Acute Pneumonia With Hypoxia or Cyanosis", "Respiratory", "CRITICAL", "High fever or shaking chills, productive rust/green cough, bluish/gray lips, rapid labored breathing; upright supported posture"),
    TopicEntry(23, "COND_SPINAL_NECK_TRAUMA", "Suspected Cervical Spine or Back Injury After Fall", "Trauma", "CRITICAL", "Neck or mid-back pain after fall with tingling, electric shock, or numbness in hands/feet; keep head and neck completely still on floor"),
    TopicEntry(24, "COND_ACUTE_LIMB_ISCHEMIA", "Sudden Arterial Blockage in Leg (Acute Limb Ischemia)", "Cardiovascular", "CRITICAL", "One leg or foot suddenly turns ice-cold, pale/mottled, numb, and severely painful at rest; keep leg level, never elevate or apply heat"),
    TopicEntry(25, "COND_HEAT_STROKE_HYPERTHERMIA", "Classic Geriatric Heat Stroke", "Metabolic", "CRITICAL", "Hot dry or drenched skin in summer heat, confusion, slurred speech, body temp >40C, bounding pulse; cool wet towels on neck/armpits, fan"),
    TopicEntry(26, "COND_HYPOTHERMIA_ELDERLY", "Indoor Geriatric Hypothermia", "Metabolic", "CRITICAL", "Violent shivering or sluggish confusion in cold room, pale cold skin, slow speech; wrap in dry warm blankets, warm sweet decaf drink if alert"),
    TopicEntry(27, "COND_MAJOR_THERMAL_BURN", "Severe or Large-Area Thermal Burn / Airway Singe", "Trauma", "CRITICAL", "Burn larger than palm, charred/white skin, or burn on face/neck/hands from stove fire; cool water briefly, clean dry sheet, no ice/grease"),
    TopicEntry(28, "COND_MEDICATION_OVERDOSE_TOXICITY", "Accidental Medication Overdose or Toxic Ingestion", "Medication", "CRITICAL", "Swallowed multiple blood pressure, sleeping, or heart pills by mistake; sit still, keep pill bottles nearby, never induce vomiting"),
    TopicEntry(29, "COND_SUDDEN_VISION_LOSS", "Sudden Painless Vision Loss or Retinal Artery/Detachment", "Neurological", "CRITICAL", "Dark curtain falling over one eye or sudden complete blackout of vision in one eye; rest seated quietly, do not rub eye"),
    TopicEntry(30, "COND_LOWER_GI_BRISK_BLEED", "Brisk Bright Red Rectal Bleeding With Dizziness", "Gastrointestinal", "CRITICAL", "Passing significant maroon or bright red blood in toilet with weakness or pale skin; lie down flat, do not strain"),

    # --- TIER 2: DOMESTIC FIRST-AID & MINOR INJURIES (Ranks 31-55) ---
    TopicEntry(31, "COND_MINOR_HOUSEHOLD_CUT", "Minor Household Cut, Paper Cut, or Superficial Kitchen Nick", "First_Aid", "ADVISORY", "Small finger cut slicing vegetables or paper cut needing a bandaid; cool tap water rinse, 3-5 min tissue pressure, apply bandaid from kit, no raw alcohol"),
    TopicEntry(32, "COND_THERMAL_BURN_SCALD", "Minor Kitchen Burn or Hot Tea/Steam Scald", "First_Aid", "ADVISORY", "Small red burn on finger/wrist from kettle, hot tea, or pan; 10-15 min cool running water, remove rings, loose sterile gauze, NEVER butter/toothpaste/ice"),
    TopicEntry(33, "COND_EPISTAXIS_NOSEBLEED", "Anterior Nosebleed (Epistaxis)", "First_Aid", "ADVISORY", "Bleeding from one or both nostrils; sit upright, lean slightly FORWARD (never tilt head back), pinch soft lower nostrils shut for 10 full minutes"),
    TopicEntry(34, "COND_GERIATRIC_SKIN_TEAR", "Fragile Elderly Skin Tear or Flap Scrape on Forearm/Shin", "First_Aid", "ADVISORY", "Thin parchment skin scraped against furniture leaving a fragile skin flap; rinse gently with saline/water, roll skin flap back in place, non-stick pad"),
    TopicEntry(35, "COND_ANKLE_TWIST_SPRAIN", "Minor Ankle Twist or Foot Sprain Without Fall", "Musculoskeletal", "ADVISORY", "Twisted ankle stepping off carpet edge; sit and elevate foot on pillow, cold pack wrapped in towel for 15 min, do not test weight immediately"),
    TopicEntry(36, "COND_SPLINTER_THORN", "Small Wooden Splinter or Plant Thorn in Finger", "First_Aid", "ADVISORY", "Tiny splinter or rose thorn under skin; wash with soap and water, pull gently at entry angle with clean tweezers from first-aid kit, apply bandaid, no needle digging"),
    TopicEntry(37, "COND_EYE_DUST_IRRITATION", "Foreign Eyelash, Dust Speck, or Gritty Eye Irritation", "First_Aid", "ADVISORY", "Scratchy watering eye from dust or eyelash; wash hands, flush gently with artificial tears/saline or clean water, blink repeatedly, never rub cornea"),
    TopicEntry(38, "COND_MINOR_SHIN_BRUISE", "Localized Bump or Contusion on Shin, Arm, or Hip (No Fall)", "First_Aid", "ADVISORY", "Bumped leg or arm against coffee table causing tender bruise; rest and apply cool towel/cold pack for 15 min, monitor expansion if on blood thinners"),
    TopicEntry(39, "COND_WRIST_HAND_STRAIN", "Minor Wrist or Thumb Strain From Lifting Pot or Opening Jar", "Musculoskeletal", "ADVISORY", "Aching wrist tendon after lifting kettle or heavy dish; rest wrist on cushion, cool compress for 10-15 min, avoid twisting heavy lids"),
    TopicEntry(40, "COND_JAMMED_PINCHED_FINGER", "Pinched or Jammed Finger in Drawer or Cabinet Door", "First_Aid", "ADVISORY", "Throbbing finger tip pinched in drawer without deep cut; hold under cool water or cool pack wrapped in cloth, elevate hand above heart, check finger flexion"),
    TopicEntry(41, "COND_TINY_GLASS_SHARD_PRICK", "Superficial Prick From Dropped Broken Glass or Ceramic", "First_Aid", "ADVISORY", "Stepped near or touched tiny glass sliver; sit down immediately so glass isn't pushed deeper, rinse gently, use damp cloth/tape or wait for family to clear floor"),
    TopicEntry(42, "COND_STUBBED_TOE_BRUISE", "Stubbed Toe on Furniture Leg or Doorframe", "First_Aid", "ADVISORY", "Sharp throbbing toe after bumping chair leg; sit and elevate foot, cool compress for 10 min, wear wide open-toe slipper, check for diabetes foot care"),
    TopicEntry(43, "COND_INSECT_MOSQUITO_BITE", "Itchy Mosquito, Ant, or Household Insect Bite", "First_Aid", "ADVISORY", "Red itchy bump on arm or ankle; wash with soap and cool water, apply cool wet cloth or soothing lotion from first-aid kit, do not scratch thin skin open"),
    TopicEntry(44, "COND_BEE_WASP_LOCAL_STING", "Localized Bee or Wasp Sting (No Breathing Trouble)", "First_Aid", "ADVISORY", "Sharp stinging welt on hand/arm without throat/lip swelling; scrape stinger sideways with card (don't squeeze sac), wash, apply cold pack wrapped in cloth"),
    TopicEntry(45, "COND_FOOT_FRICTION_BLISTER", "Shoe Friction Blister on Heel or Toe", "First_Aid", "ADVISORY", "Fluid-filled rubbing blister from tight shoes; wash gently, cover with cushioned bandaid or gauze pad from kit, NEVER pop or peel blister roof (infection risk)"),
    TopicEntry(46, "COND_EYE_SOAP_LIQUID_SPLASH", "Mild Soap, Shampoo, or Kitchen Liquid Splash in Eye", "First_Aid", "ADVISORY", "Stinging eye after accidental soap or lemon juice splash; flush continuously with gentle lukewarm tap water or saline for 5-10 minutes with eye open"),
    TopicEntry(47, "COND_TONGUE_CHEEK_BITE", "Accidental Bite of Tongue or Inner Cheek While Chewing", "First_Aid", "ADVISORY", "Small bleeding spot inside mouth after biting cheek/tongue; rinse mouth gently with cool water or mild saltwater, press clean gauze or suck ice cube gently"),
    TopicEntry(48, "COND_DENTURE_GUM_SORE", "Sore or Rubbed Gum Spot From Dentures", "First_Aid", "ADVISORY", "Tender red spot on gums under partial or full dentures; remove dentures to let gums rest, rinse mouth with warm saltwater (half tsp salt in glass of warm water)"),
    TopicEntry(49, "COND_CRACKED_BLEEDING_HEEL", "Dry Cracked Heel Fissure With Minor Oozing", "First_Aid", "ADVISORY", "Split dry skin on edge of heel; rinse with warm water, pat dry, apply plain petroleum jelly/moisturizer and clean cotton socks, cover fissure with bandaid"),
    TopicEntry(50, "COND_TORN_FINGERNAIL_SNAG", "Snagged or Partially Torn Fingernail / Hangnail", "First_Aid", "ADVISORY", "Fingernail caught on sweater or blanket; do not rip or bite nail off, tape or cover smoothly with a bandaid until trimmed cleanly with clippers"),
    TopicEntry(51, "COND_MILD_SUNBURN_EXPOSURE", "Mild Sunburn on Neck, Face, or Forearms", "First_Aid", "ADVISORY", "Warm pink sunburned skin after sitting on balcony; cool damp towel compresses, plain moisturizing cream, drink extra cool water, stay out of direct sun"),
    TopicEntry(52, "COND_DROPPED_OBJECT_ON_FOOT", "Bruised Top of Foot From Dropping Can or Book", "First_Aid", "ADVISORY", "Soreness on top of foot after dropping household object; remove shoe and sock gently, elevate foot on pillow, apply wrapped cold pack for 15 min"),
    TopicEntry(53, "COND_SHOULDER_REACH_STRAIN", "Mild Shoulder Pull Reaching for High Cabinet Shelf", "Musculoskeletal", "ADVISORY", "Twinge in top/front of shoulder after reaching overhead; rest arm supported on pillow on lap, warm or cool compress, leave high items for family"),
    TopicEntry(54, "COND_CHAPPED_BLEEDING_KNUCKLES", "Dry Chapped Skin on Hands or Split Finger Tip", "First_Aid", "ADVISORY", "Stinging tiny winter crack on knuckle or thumb tip; wash with lukewarm (not hot) water, apply thick unscented cream and cover split tip with bandaid"),
    TopicEntry(55, "COND_HOT_FOOD_PALATE_BURN", "Roof of Mouth or Tongue Burned by Hot Soup or Tea", "First_Aid", "ADVISORY", "Raw tender roof of mouth after sipping hot soup; sip cool water or cold milk slowly, stick to soft cool foods like yogurt today, avoid spicy/crunchy food"),

    # --- TIER 3: MEDICATION SAFETY, SIDE EFFECTS & POLYPHARMACY (Ranks 56-75) ---
    TopicEntry(56, "COND_MISSED_OR_DOUBLE_DOSE", "Missed Blood Pressure Pill or Uncertain Double Dose", "Medication", "ADVISORY", "Forgot whether morning blood pressure/heart pill was taken; NEVER double up to catch up, check pill organizer slot while family is notified, sit steady"),
    TopicEntry(57, "COND_MISSED_DIABETES_TABLET", "Missed Oral Diabetes Tablet (Metformin / Sulfonylurea)", "Medication", "ADVISORY", "Forgot scheduled diabetes pill with meal; do not take a double dose at next meal, check pill box, eat balanced light snack and drink water"),
    TopicEntry(58, "COND_MISSED_BLOOD_THINNER", "Missed Anticoagulant Dose (Apixaban / Rivaroxaban / Warfarin)", "Medication", "ADVISORY", "Uncertain if today's blood thinner was swallowed; never take two doses at once (bleeding hazard), hold and let family check blister pack date"),
    TopicEntry(59, "COND_MISSED_STATIN_CHOLESTEROL", "Forgot Evening Cholesterol or Statin Tablet", "Medication", "ADVISORY", "Realized evening statin was missed; completely safe to skip and simply take the normal single tablet the next evening, never take two"),
    TopicEntry(60, "COND_PILL_SWALLOWING_DIFFICULTY", "Pill Feels Stuck in Lower Throat (Esophageal Pill Retention)", "Medication", "ADVISORY", "Swallowed tablet with too little water and it feels lodged behind chest bone (no choking/breathing fine); sit upright, drink a full glass of water in steady sips, do not lie down"),
    TopicEntry(61, "COND_MORNING_PILL_NAUSEA", "Mild Nausea or Queasiness After Taking Pills on Empty Stomach", "Medication", "ADVISORY", "Stomach feels queasy 15 min after swallowing morning tablets; sit upright, nibble a plain dry cracker or piece of toast with small sips of water"),
    TopicEntry(62, "COND_ACE_INHIBITOR_DRY_COUGH", "Persistent Ticklish Dry Cough From Blood Pressure Medication", "Medication", "ADVISORY", "Chronic dry throat tickle without fever or phlegm (common with lisinopril/ramipril); sip warm water or honey water, note for doctor/family review"),
    TopicEntry(63, "COND_AMLODIPINE_ANKLE_SWELLING", "Puffy Swollen Ankles From Blood Pressure Medication", "Medication", "ADVISORY", "Painless ankle/foot puffiness in evening from calcium-channel blockers (amlodipine); prop feet up on cushioned stool while sitting, never stop BP med abruptly"),
    TopicEntry(64, "COND_EASY_BRUISING_BLOOD_THINNERS", "Painless Dark Bruises on Forearms From Blood Thinners", "Medication", "ADVISORY", "Purple flat bruises on arms without major trauma; protect arms with soft long sleeves, verify no nose/gum bleeding or black stools"),
    TopicEntry(65, "COND_SLEEP_AID_MORNING_GROGGINESS", "Morning Drowsiness or Unsteadiness From Nighttime Sleep/Allergy Pill", "Medication", "ADVISORY", "Feeling heavy-headed and unsteady after taking antihistamine or sleep tablet (fall hazard); stay seated in armchair, drink water, avoid walking unassisted"),
    TopicEntry(66, "COND_NSAID_STOMACH_IRRITATION", "Stomach Burning After Taking Painkiller (Ibuprofen / Diclofenac / Aspirin)", "Medication", "ADVISORY", "Gnawing upper stomach ache after taking pain pill; drink a small glass of milk or eat soft bread/yogurt, avoid taking additional NSAID painkillers"),
    TopicEntry(67, "COND_IRON_CALCIUM_CONSTIPATION", "Constipation or Dark Stool From Iron or Calcium Supplements", "Medication", "ADVISORY", "Hard stools or harmless dark-green/black stool from iron tablets; increase daily water intake, eat fiber-rich fruit, verify no dizziness"),
    TopicEntry(68, "COND_MEDICATION_DRY_MOUTH", "Severe Dry Mouth (Xerostomia) From Daily Medications", "Medication", "ADVISORY", "Sticky dry mouth and tongue from blood pressure or bladder pills; take frequent small sips of water, rinse mouth, suck sugar-free mint or wet lips"),
    TopicEntry(69, "COND_CONFUSED_PILL_COLOR_SHAPE", "Confusion Over Different Pill Color or Generic Box Change", "Medication", "ADVISORY", "Tablet in box looks a different color or shape than usual; pause before swallowing it, leave it on tray while family verifies pharmacy refill"),
    TopicEntry(70, "COND_DROPPED_LOST_PILL", "Dropped Tablet on Floor and Cannot Find It", "Medication", "ADVISORY", "Pill slipped out of hand onto rug/floor; do not bend head far down to the floor (dizziness risk) and do not eat floor pill; use spare from blister pack if verified"),
    TopicEntry(71, "COND_EYE_DROP_INSTILLATION_HELP", "Difficulty Putting In Glaucoma or Lubricating Eye Drops", "Medication", "ADVISORY", "Hand tremor makes aiming eye drop bottle hard; sit in chair, rest the hand holding the bottle firmly against your cheek/forehead brace, pull lower lid gently"),
    TopicEntry(72, "COND_INHALER_TECHNIQUE_TROUBLE", "Coughing or Mist Escaping When Using Asthma/COPD Inhaler", "Medication", "ADVISORY", "Puff hits back of throat instead of lungs; sit upright, exhale fully first, seal lips around mouthpiece/spacer, inhale slowly and deeply, rinse mouth after steroid inhaler"),
    TopicEntry(73, "COND_INHALER_JITTERY_TREMOR", "Mild Hand Shakiness After Using Rescue Bronchodilator Inhaler", "Medication", "ADVISORY", "Hands feel slightly shaky or heart beats slightly faster right after Ventolin/salbutamol puff; normal temporary side effect, sit quietly for 15 minutes"),
    TopicEntry(74, "COND_EXPIRED_MEDICATION_CHECK", "Question About Taking Old Syrup or Expired Pain Tablets", "Medication", "ADVISORY", "Found an old bottle of medicine in cabinet; do not take expired or unlabeled liquid/tablets, wait for family to check current prescription list"),
    TopicEntry(75, "COND_DIURETIC_FREQUENT_URINATION", "Frequent Bathroom Trips After Morning Water Pill (Furosemide / Lasix)", "Medication", "ADVISORY", "Needing to rush to bathroom every 30 min after water pill; keep hallway path clear and well-lit, stand up slowly to prevent rushing falls"),

    # --- TIER 4: CARDIOVASCULAR & CIRCULATORY EVERYDAY COMPLAINTS (Ranks 76-90) ---
    TopicEntry(76, "COND_POSTURAL_DIZZINESS", "Mild Postural Dizziness on Standing (Orthostatic Hypotension)", "Cardiovascular", "ADVISORY", "Brief lightheadedness or wooziness right after standing from bed or chair; sit right back down on edge, pump ankles/calves for 2 min, drink water"),
    TopicEntry(77, "COND_POSTPRANDIAL_HYPOTENSION", "Dizziness or Drowsy Weakness 30-60 Minutes After a Heavy Meal", "Cardiovascular", "ADVISORY", "Blood pooling in digestion after large lunch causing lightheadedness; stay seated or recline on sofa for 30 minutes after eating, sip water"),
    TopicEntry(78, "COND_DEPENDENT_ANKLE_EDEMA", "Mild Bilateral Ankle Puffiness After Sitting All Afternoon", "Cardiovascular", "ADVISORY", "Both ankles look puffy from gravity after sitting with legs down (no shortness of breath); elevate legs on a footstool/pillow and pump ankles gently"),
    TopicEntry(79, "COND_COLD_HANDS_AND_FEET", "Chronically Cold Fingers and Toes Indoors (Poor Peripheral Circulation)", "Cardiovascular", "ADVISORY", "Both hands and feet feel chilly without acute pain or color change; put on warm loose socks and sweater, wiggle toes, never put numb feet on hot radiator"),
    TopicEntry(80, "COND_VARICOSE_VEIN_HEAVY_LEGS", "Heavy Aching Lower Legs From Varicose Veins", "Cardiovascular", "ADVISORY", "Dull throbbing heaviness in calves after standing in kitchen; sit down and elevate legs above hip level on sofa cushions for 20 minutes"),
    TopicEntry(81, "COND_CAFFEINE_HEART_FLUTTER", "Brief Mild Heart Flutter After Strong Coffee or Tea", "Cardiovascular", "ADVISORY", "Single skipped beat or mild flutter after strong coffee without chest pain or dizziness; sit quietly, drink plain water, switch to decaf/herbal tea"),
    TopicEntry(82, "COND_MILD_HIGH_HOME_BP_READING", "Slightly Elevated Home Blood Pressure Reading (145-165/90) Without Symptoms", "Cardiovascular", "ADVISORY", "Home cuff shows moderately high number while anxious or right after walking; rest quietly seated for 10 min with arm supported at heart level and re-measure"),
    TopicEntry(83, "COND_MILD_LOW_HOME_BP_READING", "Slightly Low Home Blood Pressure Reading (95-105/60) Feeling Fine", "Cardiovascular", "ADVISORY", "Cuff shows slightly low number after resting; drink a glass of water, stand up slowly in stages, hold next BP pill until family checks reading"),
    TopicEntry(84, "COND_NIGHT_LEG_CRAMP", "Sudden Calf or Foot Arch Muscle Cramp (Charley Horse)", "Musculoskeletal", "ADVISORY", "Tight painful muscle knot in calf while resting; stay seated, straighten leg and flex toes upward toward shin to stretch calf, gentle warm massage"),
    TopicEntry(85, "COND_RESTLESS_LEGS_EVENING", "Creepy-Crawly Restless Legs Sensation in the Evening", "Neurological", "ADVISORY", "Uncomfortable urge to move legs while sitting on sofa at night; gentle calf stretches, warm towel compress on legs, avoid evening caffeine"),
    TopicEntry(86, "COND_MILD_EXERTIONAL_TIREDNESS", "Feeling Winded or Tired After Doing Light Household Chores", "Cardiovascular", "ADVISORY", "Tiredness after making the bed or walking across apartment (resolves within 2 min of sitting); sit down, pace daily chores with rest breaks"),
    TopicEntry(87, "COND_PULSE_AWARENESS_IN_EAR", "Hearing Heartbeat or Pulse in Ear When Lying on Pillow", "Cardiovascular", "ADVISORY", "Noticing rhythmic pulse sound against pillow at night without pain; shift head position or add an extra pillow to elevate head slightly"),
    TopicEntry(88, "COND_COMPRESSION_STOCKING_PINCH", "Compression Stocking Rolled Down and Pinching Calf", "Cardiovascular", "ADVISORY", "Elastic stocking bunched behind knee acting like a tourniquet; smooth out folds immediately or remove stocking with family help"),
    TopicEntry(89, "COND_SENILE_PURPURA_ARM_SPOT", "Flat Purple Skin Spot on Back of Hand (Actinic Purpura)", "First_Aid", "ADVISORY", "Harmless dark purple spot on sun-thinned back of hand without pain; apply gentle moisturizer, avoid tight watch straps or friction"),
    TopicEntry(90, "COND_HEAD_TILT_BACK_DIZZINESS", "Brief Dizziness When Looking Up at Ceiling or High Shelf", "Neurological", "ADVISORY", "Momentary unsteadiness when extending neck backward; sit down, keep gaze level, never climb on stepstools to reach high shelves"),

    # --- TIER 5: MUSCULOSKELETAL, MOBILITY & ICOPE FRAILTY (Ranks 91-108) ---
    TopicEntry(91, "COND_ARTHRITIC_JOINT_ACHE", "Osteoarthritic Knee or Hip Stiffness and Ache", "Musculoskeletal", "ADVISORY", "Familiar creaky morning knee/hip stiffness without fall; rest in armchair with pillow under knee, apply warm towel compress for 15 minutes"),
    TopicEntry(92, "COND_CHRONIC_LOWER_BACK_ACHE", "Mechanical Lower Back Stiffness After Sitting or Bending", "Musculoskeletal", "ADVISORY", "Dull ache across lumbar spine (WHO ICOPE low back pathway); sit in firm chair with small lumbar cushion, apply gentle warmth, avoid lifting"),
    TopicEntry(93, "COND_NECK_STIFFNESS_WRY_NECK", "Stiff Neck After Sleeping in an Awkward Position", "Musculoskeletal", "ADVISORY", "Soreness turning head left/right in the morning without fever; place a warm towel around back of neck for 15 min, turn whole body rather than twisting neck"),
    TopicEntry(94, "COND_SHOULDER_ROTATOR_ACHE", "Chronic Shoulder Ache When Dressing or Combing Hair", "Musculoskeletal", "ADVISORY", "Dull ache in outer upper arm when lifting elbow above shoulder; rest arm on armrest pillow, put shirt on sore arm first when dressing"),
    TopicEntry(95, "COND_HAND_FINGER_ARTHRITIS", "Stiff Aching Finger Knuckles and Thumb Base", "Musculoskeletal", "ADVISORY", "Bony finger joints feel stiff opening doors or holding teacup; soak hands in a bowl of comfortably warm water for 5-10 minutes and flex fingers gently"),
    TopicEntry(96, "COND_PLANTAR_HEEL_PAIN", "Sharp Heel Pain on First Steps Out of Bed (Plantar Fasciitis)", "Musculoskeletal", "ADVISORY", "Tender bottom of heel when stepping onto hard tile floor; roll foot gently over a towel, always wear cushioned supportive slippers indoors (never barefoot on tile)"),
    TopicEntry(97, "COND_GOUT_BIG_TOE_FLARE", "Acute Gout Flare-Up in Big Toe or Foot Joint", "Musculoskeletal", "ADVISORY", "Big toe joint is red, warm, swollen, and throbbing even from bedsheet weight; elevate foot on pillow, keep sheet off toe, drink plenty of plain water, cool pack"),
    TopicEntry(98, "COND_SCIATICA_LEG_TINGLING", "Sciatic Nerve Pinch Radiating Down Back of Thigh", "Musculoskeletal", "ADVISORY", "Shooting ache from buttock down back of one leg when sitting on hard chair; recline slightly with a pillow under knees to take pressure off lower spine"),
    TopicEntry(99, "COND_KNEE_BUCKLING_WEAKNESS", "Brief Knee Giving-Way or Quadriceps Weakness on Standing", "Musculoskeletal", "ADVISORY", "Knee felt weak rising from low sofa (ICOPE mobility/sarcopenia alert); use both armrests to push up slowly, keep walker/cane right beside chair"),
    TopicEntry(100, "COND_SHAKY_LEGS_FATIGUE", "Trembling Tired Legs After Standing at Kitchen Counter", "Musculoskeletal", "ADVISORY", "Thighs feel shaky after standing 10 min preparing food; sit on a kitchen chair immediately, do prep tasks while seated at the table"),
    TopicEntry(101, "COND_FOOT_ARCH_CRAMP", "Tight Cramp in the Sole or Arch of the Foot", "Musculoskeletal", "ADVISORY", "Toes curling and foot arch knotting up; stay seated, pull big toe gently upward toward ankle, roll sole over a warm water bottle"),
    TopicEntry(102, "COND_WALKING_AID_CANE_ISSUE", "Cane or Walker Feeling Wobble or Slippery Rubber Tip", "Musculoskeletal", "ADVISORY", "Walking cane tip feels slick on floor tiles; sit down and wait for assistance or move slowly along solid furniture while family checks rubber ferrule"),
    TopicEntry(103, "COND_NEAR_SLIP_FEAR_OF_FALLING", "Shaken Up After a Near-Slip or Stumble (Did Not Fall)", "Musculoskeletal", "ADVISORY", "Tripped slightly on rug edge and caught balance on wall, heart racing from fright; sit down in nearest chair for 5 min, breathe slowly, note rug hazard for family"),
    TopicEntry(104, "COND_ELBOW_TENDON_SORENESS", "Sore Outer or Inner Elbow From Carrying Bag or Teapot", "Musculoskeletal", "ADVISORY", "Tender bone on side of elbow when gripping; rest forearm on cushion, lift objects with palms facing up using both hands"),
    TopicEntry(105, "COND_UPPER_BACK_POSTURAL_ACHE", "Tired Aching Upper Back Between Shoulder Blades", "Musculoskeletal", "ADVISORY", "Muscular fatigue from sitting hunched forward watching TV; lean back against high backrest with a pillow behind shoulders and roll shoulders gently"),
    TopicEntry(106, "COND_TMJ_JAW_CHEWING_ACHE", "Sore Jaw Joint or Clicking When Chewing Tough Food", "Musculoskeletal", "ADVISORY", "Ache right in front of ear while chewing meat or bread; switch to soft cooked foods today and hold a warm washcloth against side of jaw"),
    TopicEntry(107, "COND_CALF_SORENESS_AFTER_WALK", "Mild Muscle Soreness in Both Calves After Walking", "Musculoskeletal", "ADVISORY", "Symmetric tired calves the evening after a longer walk; elevate legs on sofa footrest and apply a warm towel"),
    TopicEntry(108, "COND_DIFFICULTY_RISING_LOW_CHAIR", "Stuck in a Low Soft Sofa and Having Trouble Pushing Up", "Musculoskeletal", "ADVISORY", "Deep sofa cushion makes standing hard; slide hips forward to the very front edge of cushion first, plant feet wide under knees, push up from armrests"),

    # --- TIER 6: GASTROINTESTINAL, HYDRATION & ICOPE NUTRITION (Ranks 109-124) ---
    TopicEntry(109, "COND_HEARTBURN_INDIGESTION", "Post-Meal Heartburn, Acid Reflux, or Sour Stomach", "Gastrointestinal", "ADVISORY", "Burning behind lower breastbone/stomach after eating (no arm/jaw pain or sweating); stay sitting upright for 2 hours, sip water or chamomile tea"),
    TopicEntry(110, "COND_ABDOMINAL_BLOATING_GAS", "Bloated Full Stomach and Trapped Gas Pains", "Gastrointestinal", "ADVISORY", "Tight gassy belly after beans/fool or dairy; loosen waistband, sit comfortably or sip warm mint/anise tea, gentle clockwise belly massage"),
    TopicEntry(111, "COND_CONSTIPATION_STRAINING", "Constipation or No Bowel Movement for 2-3 Days", "Gastrointestinal", "ADVISORY", "Hard infrequent stools without severe belly pain; drink warm water in the morning, eat stewed prunes/oats/vegetables, never strain hard on toilet (fainting risk)"),
    TopicEntry(112, "COND_MILD_ACUTE_DIARRHEA", "Loose Stools or Mild Upset Stomach Without Fever", "Gastrointestinal", "ADVISORY", "2-3 loose bowel movements after food; focus on replacing fluids with water, clear soup broth, and plain rice, banana, or yogurt"),
    TopicEntry(113, "COND_MILD_NAUSEA_NO_VOMITING", "Mild Queasy Nausea After a Rich or Oily Meal", "Gastrointestinal", "ADVISORY", "Queasy stomach without chest pain or dizziness; sit upright near fresh breeze/fan, take tiny sips of cool water or ginger/mint tea, avoid strong food smells"),
    TopicEntry(114, "COND_POOR_APPETITE_SKIPPED_MEAL", "Loss of Appetite or Skipping Meals (ICOPE Nutrition Screen)", "Gastrointestinal", "ADVISORY", "Not feeling hungry all day; try a small nutrient-dense snack like a cup of yogurt, warm milk, banana, or soft egg rather than a heavy plate"),
    TopicEntry(115, "COND_MILD_DEHYDRATION_THIRST", "Dry Lips, Thirst, and Dark Yellow Urine (Mild Dehydration)", "General", "ADVISORY", "Haven't drunk enough fluids today; drink a full glass of cool water in steady sips over 10 minutes, followed by a second glass an hour later"),
    TopicEntry(116, "COND_PERSISTENT_HICCUPS", "Annoying Hiccups After Eating or Drinking Quickly", "Gastrointestinal", "ADVISORY", "Rhythmic hiccups after lunch; sit upright, take slow measured sips of cool water, or hold a gentle deep breath for 5-8 seconds"),
    TopicEntry(117, "COND_HEMORRHOID_DISCOMFORT", "Mild Hemorrhoid Soreness or Itching After Bathroom", "Gastrointestinal", "ADVISORY", "Local discomfort when sitting; use soft damp tissue or water wash instead of dry paper, sit on a soft cushion, drink extra water to keep stools soft"),
    TopicEntry(118, "COND_DAIRY_LACTOSE_RUMBLING", "Stomach Rumbling and Cramps After Drinking Milk", "Gastrointestinal", "ADVISORY", "Gurgling belly after milk; sip warm mint tea, rest seated, and prefer fermented yogurt or cheese which have much less lactose"),
    TopicEntry(119, "COND_CHEWING_FATIGUE_DENTURES", "Tired Jaw or Loose Dentures Making Solid Food Hard to Chew", "Gastrointestinal", "ADVISORY", "Difficulty chewing tough chicken or bread; moisten meals with warm soup broth or gravy and cut food into tiny bite-sized pieces"),
    TopicEntry(120, "COND_MILD_STOMACH_HUNGER_PANG", "Empty-Stomach Gnawing or Mild Hunger Weakness Between Meals", "Gastrointestinal", "ADVISORY", "Hollow feeling in stomach late afternoon; eat a banana, a few dates, or a piece of bread with cheese and a glass of water"),
    TopicEntry(121, "COND_BELCHING_FULLNESS", "Frequent Burping and Upper Belly Fullness After Eating Fast", "Gastrointestinal", "ADVISORY", "Swallowed air from eating quickly; sit upright in armchair, loosen belt, avoid carbonated sodas"),
    TopicEntry(122, "COND_FORGOT_IF_ATE_LUNCH", "Uncertainty Whether Lunch or Breakfast Was Already Eaten", "General", "ADVISORY", "Cannot recall eating midday meal; check kitchen table/sink dishes calmly and have a light healthy snack like yogurt or fruit if hungry"),
    TopicEntry(123, "COND_MILD_THROAT_DRYNESS_SWALLOW", "Scratchy Dry Throat When Swallowing Dry Bread or Rice", "Gastrointestinal", "ADVISORY", "Dry food feels slow going down without choking; always keep a glass of water at the dining table and alternate small bites with a sip of liquid"),
    TopicEntry(124, "COND_BITTER_TASTE_MORNING", "Bitter or Metallic Taste in Mouth Upon Waking", "Gastrointestinal", "ADVISORY", "Morning nighttime reflux or dry mouth taste; rinse mouth and brush tongue gently, drink a glass of warm water, sleep with an extra pillow tonight"),

    # --- TIER 7: SENSORY, NEUROLOGICAL, URINARY & ICOPE WELLBEING (Ranks 125-150) ---
    TopicEntry(125, "COND_BPPV_POSITIONAL_VERTIGO", "Brief 15-Second Room Spinning When Rolling Over in Bed (BPPV)", "Neurological", "ADVISORY", "Inner-ear crystal vertigo triggered strictly by rolling head on pillow (stops in <30s when still); pause sitting on bed edge for 2 minutes before standing"),
    TopicEntry(126, "COND_MILD_TENSION_HEADACHE", "Mild Dull Band-Like Tension Headache Across Forehead", "Neurological", "ADVISORY", "Gradual mild headache without vision loss or slurred speech; drink a glass of cool water, dim bright room lights, place cool damp cloth on forehead"),
    TopicEntry(127, "COND_TINNITUS_EAR_RINGING", "Ringing, Buzzing, or Humming Sound in the Ears (Tinnitus)", "Neurological", "ADVISORY", "Persistent quiet ringing in ears in a silent room; play soft background radio or music to mask the ringing, check if blood pressure pill was taken"),
    TopicEntry(128, "COND_HEARING_AID_WHISTLE_MUFFLED", "Hearing Aid Whistling, Dead Battery, or Muffled Earwax", "General", "ADVISORY", "ICOPE hearing pathway: hearing aid squealing or sound seems muffled; re-seat earpiece gently or switch off until family changes battery/cleans wax"),
    TopicEntry(129, "COND_BLURRY_GLASSES_EYE_STRAIN", "Mild Blurry Reading Vision From Smudged Glasses or Tired Eyes", "General", "ADVISORY", "ICOPE vision pathway: print looks fuzzy (no sudden dark curtain); wipe reading glasses lenses with a soft clean cloth and turn on a bright reading lamp"),
    TopicEntry(130, "COND_DRY_ITCHY_AGING_SKIN", "Dry Itchy Skin on Back, Arms, or Legs (Senile Xerosis)", "First_Aid", "ADVISORY", "Flaky itchy skin without rash or hives; apply plain moisturizing cream or olive oil/lotion after washing, pat skin dry gently instead of rubbing"),
    TopicEntry(131, "COND_NOCTURIA_NIGHT_BATHROOM", "Waking Multiple Times at Night to Urinate (Night Fall Hazard)", "General", "ADVISORY", "Frequent midnight trips to toilet; always turn on the bedside nightlight first, sit on bed edge for 30 seconds before walking, limit fluids 2 hours before bed"),
    TopicEntry(132, "COND_URINARY_URGENCY_LEAK", "Sudden Strong Urge to Urinate or Minor Leak (ICOPE Incontinence)", "General", "ADVISORY", "Feeling rushed to reach the bathroom; walk steadily (never run or rush in socks, which causes slips), wear easy-to-open elastic waist trousers"),
    TopicEntry(133, "COND_MILD_DYSURIA_EARLY_UTI", "Mild Burning or Stinging When Urinating (Early UTI Screen)", "General", "ADVISORY", "Stinging urination or cloudy urine without fever/confusion yet; drink plenty of plain water to flush bladder while family arranges a urine check with doctor"),
    TopicEntry(134, "COND_INSOMNIA_TROUBLE_SLEEPING", "Difficulty Falling Asleep or Tossing and Turning at Night", "General", "ADVISORY", "ICOPE sleep pathway: lying awake at night; drink a small cup of warm milk or chamomile tea, keep bedroom cool and dark, avoid taking extra sleeping pills"),
    TopicEntry(135, "COND_EARLY_MORNING_AWAKENING", "Waking Up Too Early at 4:00 AM and Feeling Bored", "General", "ADVISORY", "Woke up before dawn unable to fall back asleep; stay warm in bed or armchair with a soft lamp, listen to quiet audio, avoid walking in dark rooms"),
    TopicEntry(136, "COND_DAYTIME_DROWSINESS_NAP", "Excessive Daytime Sleepiness After Afternoon Nap", "General", "ADVISORY", "Feeling groggy after a long afternoon nap; open curtains to let natural daylight in, wash face with cool water, keep daytime naps under 30-45 minutes"),
    TopicEntry(137, "COND_INDOOR_HEAT_FATIGUE", "Feeling Overheated, Flushed, and Sweaty on a Warm Day", "General", "ADVISORY", "Warm room causing heavy sweating and sluggishness; turn on fan or AC, sponge forehead and neck with cool wet washcloth, drink a glass of cool water"),
    TopicEntry(138, "COND_CHILLS_FEELING_COLD_INDOORS", "Feeling Chilly or Shivering Slightly in a Drafty Room", "General", "ADVISORY", "Cold hands and mild shivers; close window draft, put on a warm cardigan or blanket, drink warm herbal tea, and check if forehead feels warm with fever"),
    TopicEntry(139, "COND_SEASONAL_RUNNY_NOSE_SNEEZE", "Mild Runny Nose, Sneezing, or Nasal Congestion", "Respiratory", "ADVISORY", "Common cold or dust allergy sniffles without shortness of breath; use saline nasal spray or inhale warm steam, sip warm lemon/honey tea, rest"),
    TopicEntry(140, "COND_MORNING_HOARSE_VOICE", "Raspy or Hoarse Voice First Thing in the Morning", "Respiratory", "ADVISORY", "Dry vocal cords from mouth-breathing or nighttime reflux; sip warm water slowly and rest voice for an hour"),
    TopicEntry(141, "COND_ESSENTIAL_HAND_TREMOR", "Mild Shaky Hands When Holding a Full Teacup or Spoon", "Neurological", "ADVISORY", "Benign action tremor spilling tea; fill cups only halfway full, hold mugs with both hands or elbows braced on the table"),
    TopicEntry(142, "COND_MISPLACED_HOUSEHOLD_ITEM", "Frustration Over Misplacing Eyeglasses, Keys, or TV Remote", "General", "ADVISORY", "Everyday benign forgetfulness; stay calm seated while we recall the last room visited (check beside the armchair, bedside table, or dining table)"),
    TopicEntry(143, "COND_LONELINESS_LOW_MOOD", "Feeling Lonely, Bored, or Missing Family Today (ICOPE Mood)", "General", "ADVISORY", "ICOPE psychological wellbeing: feeling down or isolated at home; offer warm conversation, reminisce about family stories, and send a note so family calls soon"),
    TopicEntry(144, "COND_EVENING_ANXIETY_RESTLESSNESS", "Evening Restlessness or Mild Worry as the House Gets Quiet", "General", "ADVISORY", "Uneasy feeling at dusk/sunset; turn on warm living room lights early before dark, sit in favorite armchair, breathe slowly together"),
    TopicEntry(145, "COND_VIVID_DREAM_STARTLE", "Waking Up Startled From a Vivid Dream or Nightmare", "General", "ADVISORY", "Heart beating fast right after waking from a bad dream; remind elder they are safe at home in their own bed, take slow deep breaths and a sip of water"),
    TopicEntry(146, "COND_EYE_FATIGUE_FROM_TV", "Tired Watery Eyes After Watching Television", "General", "ADVISORY", "Eye strain from looking at TV screen in a dark room; turn on a soft room lamp behind/beside the sofa, close eyes for 5 minutes, use lubricating drops"),
    TopicEntry(147, "COND_CAFFEINE_WITHDRAWAL_HEADACHE", "Mild Morning Headache From Skipping Usual Morning Tea or Coffee", "General", "ADVISORY", "Dull morning headache on days morning tea was delayed; have your normal morning cup of tea with breakfast and a glass of water"),
    TopicEntry(148, "COND_DRY_NASAL_PASSAGES_CRUST", "Dry Crusty Nose From Air Conditioning or Winter Air", "First_Aid", "ADVISORY", "Dryness inside nostrils (nosebleed trigger); dab a tiny amount of plain saline spray or petroleum jelly inside the very front rim of nostril, do not pick"),
    TopicEntry(149, "COND_HICCUP_COUGH_AFTER_WATER", "Brief Cough After Water Went Down Slightly Fast (Cleared Easily)", "Respiratory", "ADVISORY", "Small sip of water tickled throat causing 2-3 clear coughs (breathing normally now); sit upright, take smaller sips with chin slightly tucked"),
    TopicEntry(150, "COND_GENERAL_FEELING_OFF_FATIGUE", "Feeling 'Not Quite Myself' or Generally Sluggish Today", "General", "ADVISORY", "Nonspecific geriatric fatigue without acute red flags; sit comfortably, check hydration and today's pill schedule, and log an advisory check-in for family"),
)


def validate_generated_markdown(md_text: str, expected_id: str) -> Tuple[bool, str]:
    """Strictly validates that a generated Markdown string conforms to MediBot's Section-Split schema."""
    if f"# ID: {expected_id}" not in md_text:
        return False, f"Missing exact `# ID: {expected_id}` header"

    required_headers = [
        "**Condition Name:**",
        "**Category:**",
        "**Severity Floor:**",
        "## Colloquial Symptom Presentation & Provocative Triggers",
        "## Immediate Practical Steps",
        "## Absolute Contraindications",
        "## Escalation Check",
        "## Sources",
    ]
    for h in required_headers:
        if h not in md_text:
            return False, f"Missing required section header: {h}"

    if "Elder Slang Cues:" not in md_text:
        return False, "Missing `Elder Slang Cues:` line inside Colloquial Symptom Presentation"

    return True, "OK"


def build_clinical_generation_prompt(entry: TopicEntry) -> str:
    return (
        "You are a geriatric clinical documentation architect building an on-device First-Aid & Triage RAG corpus "
        "for an autonomous elderly home-care robot.\n"
        "Generate a single structured Markdown document for the condition specified below.\n\n"
        "MANDATORY SCHEMA (Output ONLY raw Markdown matching this exact header layout, with no code fences):\n\n"
        f"# ID: {entry.cond_id}\n\n"
        f"**Condition Name:** {entry.title}\n"
        f"**Category:** {entry.category}\n"
        f"**Severity Floor:** {entry.severity_floor}\n\n"
        "## Colloquial Symptom Presentation & Provocative Triggers\n"
        "- **Anatomical Pain Sites:** (specific body areas / systems involved)\n"
        "- **Sensation Character:** (how the symptom feels physically to an older adult)\n"
        "- **Elder Slang Cues:** (5 to 6 realistic double-quoted natural-language sentences an 80-year-old would actually say out loud to the robot)\n\n"
        "## Immediate Practical Steps\n"
        "- (2 to 3 concise, concrete step-by-step physical actions the elder can safely do right now at home, including using their first-aid kit for bandaids/gauze if applicable)\n\n"
        "## Absolute Contraindications\n"
        "- (2 concise bullet points on dangerous mistakes to avoid—e.g. never put butter/toothpaste on burns, never tilt head backward on nosebleeds, never double-dose missed pills, never stand up quickly after dizziness/falls)\n\n"
        "## Escalation Check\n"
        "(One clear, specific follow-up question for the robot to ask to check for red-flag worsening)\n\n"
        "## Sources\n"
        "- (Cite specific NCBI StatPearls book ID, WHO ICOPE Guideline, or American Red Cross / AHA / ASA protocol)\n\n"
        f"CLINICAL FOCUS NOTES FOR THIS CONDITION: {entry.clinical_focus}"
    )


def generate_corpus_with_gemini(
    corpus_dir: str = CORPUS_DIR,
    limit: int = 150,
    force_regenerate: bool = False,
    model_chain: Tuple[str, ...] = MODEL_FALLBACK_CHAIN,
) -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.")
        sys.exit(1)

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=HTTP_TIMEOUT_MS),
    )
    os.makedirs(corpus_dir, exist_ok=True)

    target_entries = RANKED_150_CLINICAL_MANIFEST[: max(1, min(limit, len(RANKED_150_CLINICAL_MANIFEST)))]
    last_request_ts_by_model: Dict[str, float] = {}
    generated_count = 0
    skipped_count = 0

    for entry in target_entries:
        out_path = os.path.join(corpus_dir, f"{entry.cond_id}.md")
        if os.path.exists(out_path) and not force_regenerate:
            skipped_count += 1
            continue

        prompt = build_clinical_generation_prompt(entry)
        saved_this_entry = False

        for model_name in model_chain:
            min_interval = MODEL_MIN_INTERVAL_S.get(model_name, DEFAULT_MIN_INTERVAL_S)
            last_ts = last_request_ts_by_model.get(model_name, 0.0)
            elapsed = time.monotonic() - last_ts
            if last_ts > 0.0 and elapsed < min_interval:
                time.sleep(min_interval - elapsed)

            try:
                last_request_ts_by_model[model_name] = time.monotonic()
                print(
                    f"[Rank #{entry.rank:03d}/{len(target_entries):03d}] "
                    f"Trying {model_name} for {entry.cond_id} ({entry.severity_floor})..."
                )
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    ),
                )
                raw_text = (resp.text or "").strip()
                raw_text = re.sub(r"^```(?:markdown|md)?\s*", "", raw_text)
                raw_text = re.sub(r"\s*```$", "", raw_text).strip()

                is_valid, err = validate_generated_markdown(raw_text, entry.cond_id)
                if not is_valid:
                    print(f"  [Schema Mismatch on {model_name}] {err}. Cascading to next model...")
                    continue

                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(raw_text + "\n")
                generated_count += 1
                saved_this_entry = True
                print(f"  [OK via {model_name}] Saved {out_path}")
                break

            except Exception as e:
                print(f"  [{model_name} Unavailable/Busy] {e}. Cascading to next model...")

        if not saved_this_entry:
            print(
                f"\n[STOPPED] All models in fallback chain {model_chain} are currently busy/rate-limited "
                f"on {entry.cond_id}. Exiting cleanly—re-run later to resume from checkpoint."
            )
            break

    print(
        f"\n[Summary] Generated: {generated_count} | "
        f"Skipped (Already Exists): {skipped_count} | Directory: {corpus_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MediBot 150-Topic Ranked Geriatric RAG Corpus")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(MODEL_FALLBACK_CHAIN),
        help="Comma-separated fallback chain of Gemini model IDs.",
    )
    args = parser.parse_args()
    chain = tuple(m.strip() for m in args.models.split(",") if m.strip())
    generate_corpus_with_gemini(CORPUS_DIR, limit=args.limit, force_regenerate=args.force, model_chain=chain)


if __name__ == "__main__":
    main()