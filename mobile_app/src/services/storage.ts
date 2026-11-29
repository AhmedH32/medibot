import AsyncStorage from "@react-native-async-storage/async-storage";
import * as Crypto from "expo-crypto";
import type { PairedRobotSession } from "../types/contract";

const SESSION_KEY = "medibot_paired_session_v1";
const DEVICE_ID_KEY = "medibot_device_id_v1";
const LAST_ALERT_EPOCH_KEY = "medibot_last_alert_epoch_v1";

export async function getOrCreateDeviceId(): Promise<string> {
  const existing = await AsyncStorage.getItem(DEVICE_ID_KEY);
  if (existing) {
    return existing;
  }
  const created = `dev_${Crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
  await AsyncStorage.setItem(DEVICE_ID_KEY, created);
  return created;
}

export async function loadPairedSession(): Promise<PairedRobotSession | null> {
  const raw = await AsyncStorage.getItem(SESSION_KEY);
  if (!raw) {
    return null;
  }
  try {
    const parsed = JSON.parse(raw) as Partial<PairedRobotSession>;
    if (!parsed.robotId || !parsed.pairPinHash) {
      return null;
    }
    const deviceId = parsed.deviceId || (await getOrCreateDeviceId());
    return {
      robotId: parsed.robotId,
      pairPinHash: parsed.pairPinHash,
      deviceId,
    };
  } catch {
    return null;
  }
}

export async function savePairedSession(
  robotId: string,
  pairPinHash: string
): Promise<PairedRobotSession> {
  const deviceId = await getOrCreateDeviceId();
  const session: PairedRobotSession = {
    robotId: robotId.trim(),
    pairPinHash,
    deviceId,
  };
  await AsyncStorage.setItem(SESSION_KEY, JSON.stringify(session));
  return session;
}

export async function clearPairedSession(): Promise<void> {
  await AsyncStorage.removeItem(SESSION_KEY);
}

export async function loadLastAlertEpoch(): Promise<number> {
  const raw = await AsyncStorage.getItem(LAST_ALERT_EPOCH_KEY);
  const parsed = raw ? Number(raw) : 0;
  return Number.isFinite(parsed) ? parsed : 0;
}

export async function saveLastAlertEpoch(epochSec: number): Promise<void> {
  await AsyncStorage.setItem(LAST_ALERT_EPOCH_KEY, String(Math.floor(epochSec)));
}