import { getApp, getApps, initializeApp, type FirebaseApp } from "firebase/app";
import {
  collection,
  doc,
  getDoc,
  getFirestore,
  initializeFirestore,
  limit,
  onSnapshot,
  orderBy,
  query,
  setDoc,
  type Firestore,
  type Unsubscribe,
} from "firebase/firestore";
import * as Crypto from "expo-crypto";
import type {
  CloudEventDoc,
  ElderProfileDoc,
  FcmTokenDoc,
  MedicationScheduleItem,
  ResetCommandDoc,
  ResetCommandType,
  RobotRootDoc,
  RobotStateDoc,
} from "../types/contract";

const firebaseConfig = {
  apiKey: process.env.EXPO_PUBLIC_FIREBASE_API_KEY ?? "",
  authDomain: process.env.EXPO_PUBLIC_FIREBASE_AUTH_DOMAIN ?? "",
  projectId: process.env.EXPO_PUBLIC_FIREBASE_PROJECT_ID ?? "",
  storageBucket: process.env.EXPO_PUBLIC_FIREBASE_STORAGE_BUCKET ?? "",
  messagingSenderId: process.env.EXPO_PUBLIC_FIREBASE_MESSAGING_SENDER_ID ?? "",
  appId: process.env.EXPO_PUBLIC_FIREBASE_APP_ID ?? "",
};

let cachedDb: Firestore | null = null;

export function assertFirebaseConfigured(): void {
  if (!firebaseConfig.apiKey || !firebaseConfig.projectId) {
    throw new Error(
      "Missing Firebase env vars in mobile_app/.env (EXPO_PUBLIC_FIREBASE_API_KEY / PROJECT_ID)."
    );
  }
}

export function getFirebaseDb(): Firestore {
  if (cachedDb) {
    return cachedDb;
  }
  assertFirebaseConfigured();

  let app: FirebaseApp;
  if (getApps().length === 0) {
    app = initializeApp(firebaseConfig);
    try {
      // Required on React Native so Firestore WebChannel streams don't stall on mobile networks
      cachedDb = initializeFirestore(app, {
        experimentalAutoDetectLongPolling: true,
      });
    } catch {
      cachedDb = getFirestore(app);
    }
  } else {
    app = getApp();
    cachedDb = getFirestore(app);
  }
  return cachedDb;
}

/** Byte-for-byte match with Python CompanionMemoryManager.hash_pin() */
export async function hashPairPin(pin: string): Promise<string> {
  return Crypto.digestStringAsync(
    Crypto.CryptoDigestAlgorithm.SHA256,
    pin.trim()
  );
}

/** Called when provisioning a new MediBot so root pair_pin_hash exists for family pairing. */
export async function registerRobotRoot(
  robotId: string,
  pairPinHash: string
): Promise<void> {
  const db = getFirebaseDb();
  const payload: RobotRootDoc = {
    robot_id: robotId.trim(),
    pair_pin_hash: pairPinHash,
    updated_epoch: Math.floor(Date.now() / 1000),
  };
  await setDoc(doc(db, "robots", robotId.trim()), payload, { merge: true });
}

/** Verifies candidate 6-digit PIN against robots/{robotId}.pair_pin_hash. */
export async function verifyRobotPairing(
  robotId: string,
  candidatePin: string
): Promise<{ ok: boolean; pairPinHash: string; reason?: string }> {
  const trimmedId = robotId.trim();
  const candidateHash = await hashPairPin(candidatePin);
  const db = getFirebaseDb();
  const snap = await getDoc(doc(db, "robots", trimmedId));

  if (!snap.exists()) {
    return {
      ok: false,
      pairPinHash: candidateHash,
      reason: `Robot "${trimmedId}" was not found in Firestore. Provision it first or check the ID.`,
    };
  }

  const data = snap.data() as Partial<RobotRootDoc>;
  if (!data.pair_pin_hash) {
    return {
      ok: false,
      pairPinHash: candidateHash,
      reason: "Robot record exists but has no pair_pin_hash configured.",
    };
  }

  if (data.pair_pin_hash !== candidateHash) {
    return {
      ok: false,
      pairPinHash: candidateHash,
      reason: "Invalid 6-digit pairing PIN.",
    };
  }

  return { ok: true, pairPinHash: candidateHash };
}

export function subscribeRobotState(
  robotId: string,
  onData: (state: RobotStateDoc | null) => void,
  onError?: (err: Error) => void
): Unsubscribe {
  const db = getFirebaseDb();
  const ref = doc(db, "robots", robotId, "status", "robot_state");
  return onSnapshot(
    ref,
    (snap) => {
      onData(snap.exists() ? (snap.data() as RobotStateDoc) : null);
    },
    (err) => onError?.(err)
  );
}

export function subscribeEventsLog(
  robotId: string,
  onData: (events: CloudEventDoc[]) => void,
  onError?: (err: Error) => void,
  maxItems = 80
): Unsubscribe {
  const db = getFirebaseDb();
  const q = query(
    collection(db, "robots", robotId, "events_log"),
    orderBy("timestamp_epoch", "desc"),
    limit(maxItems)
  );
  return onSnapshot(
    q,
    (snap) => {
      const list: CloudEventDoc[] = [];
      snap.forEach((d) => {
        list.push(d.data() as CloudEventDoc);
      });
      onData(list);
    },
    (err) => onError?.(err)
  );
}

export function subscribeElderProfile(
  robotId: string,
  onData: (profile: ElderProfileDoc | null) => void,
  onError?: (err: Error) => void
): Unsubscribe {
  const db = getFirebaseDb();
  const ref = doc(db, "robots", robotId, "config", "user_profile");
  return onSnapshot(
    ref,
    (snap) => {
      onData(snap.exists() ? (snap.data() as ElderProfileDoc) : null);
    },
    (err) => onError?.(err)
  );
}

export async function saveElderProfile(
  robotId: string,
  pairPinHash: string,
  profile: ElderProfileDoc
): Promise<void> {
  const db = getFirebaseDb();
  const ref = doc(db, "robots", robotId, "config", "user_profile");
  const payload: ElderProfileDoc = {
    ...profile,
    updated_epoch: Math.floor(Date.now() / 1000),
    pair_pin_hash: pairPinHash,
  };
  await setDoc(ref, payload, { merge: true });
}

export function subscribeMedSchedules(
  robotId: string,
  onData: (schedules: MedicationScheduleItem[]) => void,
  onError?: (err: Error) => void
): Unsubscribe {
  const db = getFirebaseDb();
  const ref = doc(db, "robots", robotId, "schedules", "medications");
  return onSnapshot(
    ref,
    (snap) => {
      if (!snap.exists()) {
        onData([]);
        return;
      }
      const data = snap.data() as { schedules?: MedicationScheduleItem[] };
      onData(Array.isArray(data.schedules) ? data.schedules : []);
    },
    (err) => onError?.(err)
  );
}

export async function saveMedSchedules(
  robotId: string,
  pairPinHash: string,
  schedules: MedicationScheduleItem[]
): Promise<void> {
  const db = getFirebaseDb();
  const ref = doc(db, "robots", robotId, "schedules", "medications");
  await setDoc(ref, {
    schedules,
    updated_epoch: Math.floor(Date.now() / 1000),
    pair_pin_hash: pairPinHash,
  });
}

export function subscribeResetCommand(
  robotId: string,
  onData: (cmd: ResetCommandDoc | null) => void,
  onError?: (err: Error) => void
): Unsubscribe {
  const db = getFirebaseDb();
  const ref = doc(db, "robots", robotId, "commands", "reset");
  return onSnapshot(
    ref,
    (snap) => {
      onData(snap.exists() ? (snap.data() as ResetCommandDoc) : null);
    },
    (err) => onError?.(err)
  );
}

/** Sends a SHA-256 PIN-authenticated remote unlock command (zero plaintext PIN in Firestore). */
export async function sendRemoteResetCommand(
  robotId: string,
  candidatePin: string,
  deviceId: string,
  command: ResetCommandType
): Promise<ResetCommandDoc> {
  const pinHash = await hashPairPin(candidatePin);
  const nowSec = Math.floor(Date.now() / 1000);
  const payload: ResetCommandDoc = {
    request_id: `rst_${nowSec}_${Crypto.randomUUID().slice(0, 8)}`,
    command,
    pair_pin_hash: pinHash,
    requested_epoch: nowSec,
    requested_by_device: deviceId,
    status: "PENDING",
  };
  const db = getFirebaseDb();
  await setDoc(doc(db, "robots", robotId, "commands", "reset"), payload);
  return payload;
}

export async function upsertFcmDeviceToken(
  robotId: string,
  tokenDoc: FcmTokenDoc
): Promise<void> {
  const db = getFirebaseDb();
  await setDoc(
    doc(db, "robots", robotId, "fcm_tokens", tokenDoc.device_id),
    tokenDoc,
    { merge: true }
  );
}