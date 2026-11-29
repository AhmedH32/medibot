import Constants, { ExecutionEnvironment } from "expo-constants";
import * as Device from "expo-device";
import * as Notifications from "expo-notifications";
import { Linking, Platform } from "react-native";
import type { CloudEventDoc, PairedRobotSession } from "../types/contract";
import { upsertFcmDeviceToken } from "./firebase";

export const CRITICAL_CHANNEL_ID = "medibot_critical_v2";
const LEGACY_CRITICAL_CHANNEL_ID = "medibot_critical";
const CRITICAL_SOUND_FILE = "emergency_siren.wav";

let handlerConfigured = false;
let channelsReady = false;

export function isRunningInExpoGo(): boolean {
  const execEnv = Constants.executionEnvironment;
  const ownership = (Constants as unknown as { appOwnership?: string }).appOwnership;
  return (
    execEnv === ExecutionEnvironment.StoreClient ||
    ownership === "expo"
  );
}

export function ensureNotificationHandler(): void {
  if (handlerConfigured) {
    return;
  }
  try {
    Notifications.setNotificationHandler({
      handleNotification: async () => ({
        shouldShowBanner: true,
        shouldShowList: true,
        shouldPlaySound: true,
        shouldSetBadge: true,
      }),
    });
    handlerConfigured = true;
  } catch {
    // Non-fatal in restricted runtimes
  }
}

async function createOrUpdateCriticalChannel(recreate: boolean): Promise<boolean> {
  if (Platform.OS !== "android" || isRunningInExpoGo()) {
    return false;
  }
  try {
    await Notifications.deleteNotificationChannelAsync(LEGACY_CRITICAL_CHANNEL_ID).catch(() => {});
    if (recreate) {
      await Notifications.deleteNotificationChannelAsync(CRITICAL_CHANNEL_ID).catch(() => {});
    }

    await Notifications.setNotificationChannelAsync(CRITICAL_CHANNEL_ID, {
      name: "MediBot Critical Emergencies",
      importance: Notifications.AndroidImportance.MAX,
      sound: CRITICAL_SOUND_FILE,
      bypassDnd: true,
      vibrationPattern: [0, 500, 200, 500, 200, 500],
      lightColor: "#DC2626",
      lockscreenVisibility: Notifications.AndroidNotificationVisibility.PUBLIC,
      audioAttributes: {
        usage: Notifications.AndroidAudioUsage.ALARM,
        contentType: Notifications.AndroidAudioContentType.SONIFICATION,
      },
    });
    channelsReady = true;

    const ch = await Notifications.getNotificationChannelAsync(CRITICAL_CHANNEL_ID);
    return Boolean(ch?.bypassDnd);
  } catch {
    return false;
  }
}

export async function setupNotificationChannelsAndPermissions(): Promise<{
  granted: boolean;
  dndBypassGranted: boolean | null;
}> {
  ensureNotificationHandler();

  let dndBypassGranted: boolean | null = null;
  if (Platform.OS === "android" && !isRunningInExpoGo()) {
    try {
      await Notifications.setNotificationChannelAsync("default", {
        name: "MediBot General Alerts",
        importance: Notifications.AndroidImportance.HIGH,
      });
      dndBypassGranted = await createOrUpdateCriticalChannel(false);
    } catch {
      channelsReady = false;
      dndBypassGranted = false;
    }
  }

  if (!Device.isDevice) {
    return { granted: false, dndBypassGranted };
  }

  try {
    const existing = await Notifications.getPermissionsAsync();
    let finalStatus = existing.status;
    if (finalStatus !== "granted") {
      const requested = await Notifications.requestPermissionsAsync();
      finalStatus = requested.status;
    }
    return { granted: finalStatus === "granted", dndBypassGranted };
  } catch {
    return { granted: false, dndBypassGranted };
  }
}

/**
 * Prompts for notification permission in-app if Android allows re-prompting,
 * otherwise opens the OS App Settings page directly.
 */
export async function requestOrOpenNotificationSettings(): Promise<boolean> {
  try {
    const current = await Notifications.getPermissionsAsync();
    if (current.status === "granted") {
      return true;
    }
    if (current.canAskAgain) {
      const req = await Notifications.requestPermissionsAsync();
      if (req.status === "granted") {
        return true;
      }
    }
  } catch {
    // Fall through to system settings
  }
  await Linking.openSettings();
  return false;
}

/**
 * Re-checks and refreshes the critical channel after returning from Android DND Access settings.
 * Returns null on iOS / Expo Go, or boolean on standalone Android builds.
 */
export async function refreshCriticalChannelDndStatus(): Promise<boolean | null> {
  if (Platform.OS !== "android" || isRunningInExpoGo()) {
    return null;
  }
  try {
    const existing = await Notifications.getNotificationChannelAsync(CRITICAL_CHANNEL_ID);
    if (existing?.bypassDnd) {
      return true;
    }
    return await createOrUpdateCriticalChannel(true);
  } catch {
    return false;
  }
}

/** Opens Android's Do Not Disturb Access toggle screen in one tap. */
export async function openDndAccessSettings(): Promise<void> {
  if (Platform.OS !== "android") {
    return;
  }
  try {
    await Linking.sendIntent("android.settings.NOTIFICATION_POLICY_ACCESS_SETTINGS");
  } catch {
    await Linking.openSettings();
  }
}

/**
 * Registers the native FCM device token in Firestore when running in a standalone APK.
 * Safely uses local notifications only in Expo Go.
 */
export async function registerNativeFcmTokenIfSupported(
  session: PairedRobotSession
): Promise<{
  status: "registered" | "expo_go_local_only" | "denied" | "error";
  dndBypassGranted: boolean | null;
  detail?: string;
}> {
  try {
    const { granted, dndBypassGranted } = await setupNotificationChannelsAndPermissions();
    if (!granted) {
      return {
        status: "denied",
        dndBypassGranted,
        detail: "Notification permission not granted.",
      };
    }

    if (isRunningInExpoGo()) {
      return { status: "expo_go_local_only", dndBypassGranted: null };
    }

    const pushToken = await Notifications.getDevicePushTokenAsync();
    const rawToken =
      typeof pushToken.data === "string" ? pushToken.data : String(pushToken.data);
    const platform =
      Platform.OS === "android" ? "android" : Platform.OS === "ios" ? "ios" : "web";

    await upsertFcmDeviceToken(session.robotId, {
      device_id: session.deviceId,
      fcm_token: rawToken,
      platform,
      pair_pin_hash: session.pairPinHash,
      updated_epoch: Math.floor(Date.now() / 1000),
    });
    return { status: "registered", dndBypassGranted };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg.toLowerCase().includes("expo go") || msg.toLowerCase().includes("sdk 53")) {
      return { status: "expo_go_local_only", dndBypassGranted: null };
    }
    return {
      status: "error",
      dndBypassGranted: null,
      detail: "Background push unavailable on this device.",
    };
  }
}

/** Fires an immediate local device notification for CRITICAL or ADVISORY events while listening. */
export async function triggerLocalEventNotification(
  evt: CloudEventDoc
): Promise<void> {
  if (evt.severity === "INFO") {
    return;
  }
  ensureNotificationHandler();
  try {
    const isCritical = evt.severity === "CRITICAL";
    const trigger =
      Platform.OS === "android" && channelsReady
        ? {
            channelId: isCritical ? CRITICAL_CHANNEL_ID : "default",
          }
        : null;

    await Notifications.scheduleNotificationAsync({
      content: {
        title: `${isCritical ? "EMERGENCY: " : "Advisory: "}${evt.title}`,
        body: evt.summary,
        data: {
          event_id: evt.event_id,
          severity: evt.severity,
          category: evt.category,
        },
        sound: isCritical ? CRITICAL_SOUND_FILE : true,
        priority: isCritical
          ? Notifications.AndroidNotificationPriority.MAX
          : Notifications.AndroidNotificationPriority.HIGH,
      },
      trigger,
    });
  } catch {
    // Do not crash UI if OS blocks local notification delivery
  }
}