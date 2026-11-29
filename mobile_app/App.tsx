import React, { useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  AppState,
  Pressable,
  StyleSheet,
  Text,
  View,
} from "react-native";
import { StatusBar } from "expo-status-bar";
import { Ionicons } from "@expo/vector-icons";
import {
  SafeAreaProvider,
  useSafeAreaInsets,
} from "react-native-safe-area-context";
import {
  subscribeElderProfile,
  subscribeEventsLog,
  subscribeMedSchedules,
  subscribeResetCommand,
  subscribeRobotState,
} from "./src/services/firebase";
import {
  openDndAccessSettings,
  refreshCriticalChannelDndStatus,
  registerNativeFcmTokenIfSupported,
  requestOrOpenNotificationSettings,
  triggerLocalEventNotification,
} from "./src/services/notifications";
import {
  clearPairedSession,
  loadLastAlertEpoch,
  loadPairedSession,
  saveLastAlertEpoch,
  savePairedSession,
} from "./src/services/storage";
import type {
  CloudEventDoc,
  ElderProfileDoc,
  MedicationScheduleItem,
  PairedRobotSession,
  ResetCommandDoc,
  RobotStateDoc,
} from "./src/types/contract";
import { PairScreen } from "./src/screens/PairScreen";
import { DashboardScreen } from "./src/screens/DashboardScreen";
import { EventsScreen } from "./src/screens/EventsScreen";
import { MedicationsScreen } from "./src/screens/MedicationsScreen";
import { ProfileScreen } from "./src/screens/ProfileScreen";
import { COLORS } from "./src/theme";

type TabKey = "dashboard" | "events" | "meds" | "profile";

function MainShell() {
  const insets = useSafeAreaInsets();
  const [booting, setBooting] = useState(true);
  const [session, setSession] = useState<PairedRobotSession | null>(null);
  const [activeTab, setActiveTab] = useState<TabKey>("dashboard");

  const [robotState, setRobotState] = useState<RobotStateDoc | null>(null);
  const [events, setEvents] = useState<CloudEventDoc[]>([]);
  const [profile, setProfile] = useState<ElderProfileDoc | null>(null);
  const [schedules, setSchedules] = useState<MedicationScheduleItem[]>([]);
  const [resetCommand, setResetCommand] = useState<ResetCommandDoc | null>(null);
  const [pushStatusLabel, setPushStatusLabel] = useState(
    "Initializing notifications..."
  );
  const [notifDenied, setNotifDenied] = useState(false);
  const [dndBypassGranted, setDndBypassGranted] = useState<boolean | null>(null);

  const lastAlertEpochRef = useRef<number>(0);
  const initialEventsLoadedRef = useRef<boolean>(false);
  const pushRegisteredRef = useRef<boolean>(false);

  useEffect(() => {
    let mounted = true;
    (async () => {
      const [saved, lastEpoch] = await Promise.all([
        loadPairedSession(),
        loadLastAlertEpoch(),
      ]);
      if (!mounted) return;
      lastAlertEpochRef.current = lastEpoch;
      setSession(saved);
      setBooting(false);
    })();
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (!session) {
      setRobotState(null);
      setEvents([]);
      setProfile(null);
      setSchedules([]);
      setResetCommand(null);
      setNotifDenied(false);
      setDndBypassGranted(null);
      initialEventsLoadedRef.current = false;
      pushRegisteredRef.current = false;
      return;
    }

    let cancelled = false;
    pushRegisteredRef.current = false;

    const syncPushAndPermissions = async () => {
      try {
        const res = await registerNativeFcmTokenIfSupported(session);
        if (cancelled) return;
        setDndBypassGranted(res.dndBypassGranted);
        if (res.status === "registered") {
          pushRegisteredRef.current = true;
          setNotifDenied(false);
          setPushStatusLabel(
            res.dndBypassGranted
              ? "Background Push Active • Emergency Siren Bypasses DND"
              : "Background Push Active • Emergency Siren Channel Ready"
          );
        } else if (res.status === "expo_go_local_only") {
          pushRegisteredRef.current = true;
          setNotifDenied(false);
          setPushStatusLabel(
            "Expo Go Mode: Live Firestore local alerts active (APK enables background FCM)"
          );
        } else if (res.status === "denied") {
          pushRegisteredRef.current = false;
          setNotifDenied(true);
          setPushStatusLabel("Notifications disabled in Android settings");
        } else {
          setNotifDenied(false);
          setPushStatusLabel(`Push init warning: ${res.detail ?? "unknown error"}`);
        }
      } catch (err) {
        if (!cancelled) {
          setPushStatusLabel(
            `Push init error: ${err instanceof Error ? err.message : String(err)}`
          );
        }
      }
    };

    void syncPushAndPermissions();

    const appStateSub = AppState.addEventListener("change", (nextState) => {
      if (nextState !== "active") return;
      if (!pushRegisteredRef.current) {
        void syncPushAndPermissions();
        return;
      }
      void refreshCriticalChannelDndStatus().then((granted) => {
        if (cancelled || granted === null) return;
        setDndBypassGranted(granted);
        if (granted) {
          setPushStatusLabel("Background Push Active • Emergency Siren Bypasses DND");
        }
      });
    });

    const unsubState = subscribeRobotState(session.robotId, setRobotState);
    const unsubProfile = subscribeElderProfile(session.robotId, setProfile);
    const unsubMeds = subscribeMedSchedules(session.robotId, setSchedules);
    const unsubReset = subscribeResetCommand(session.robotId, setResetCommand);
    const unsubEvents = subscribeEventsLog(session.robotId, (incoming) => {
      setEvents(incoming);

      if (!initialEventsLoadedRef.current) {
        initialEventsLoadedRef.current = true;
        const newest = incoming[0]?.timestamp_epoch ?? 0;
        if (lastAlertEpochRef.current === 0 && newest > 0) {
          lastAlertEpochRef.current = newest;
          void saveLastAlertEpoch(newest);
          return;
        }
      }

      const fresh = incoming.filter(
        (e) =>
          e.severity !== "INFO" &&
          e.timestamp_epoch > lastAlertEpochRef.current
      );
      if (fresh.length > 0) {
        const newestEpoch = Math.max(...fresh.map((e) => e.timestamp_epoch));
        lastAlertEpochRef.current = newestEpoch;
        void saveLastAlertEpoch(newestEpoch);
        void triggerLocalEventNotification(fresh[0]);
      }
    });

    return () => {
      cancelled = true;
      appStateSub.remove();
      unsubState();
      unsubProfile();
      unsubMeds();
      unsubReset();
      unsubEvents();
    };
  }, [session]);

  const handleEnableNotifications = async () => {
    if (!session) return;
    const grantedNow = await requestOrOpenNotificationSettings();
    if (grantedNow) {
      const res = await registerNativeFcmTokenIfSupported(session);
      setDndBypassGranted(res.dndBypassGranted);
      if (res.status === "registered") {
        pushRegisteredRef.current = true;
        setNotifDenied(false);
        setPushStatusLabel(
          res.dndBypassGranted
            ? "Background Push Active • Emergency Siren Bypasses DND"
            : "Background Push Active • Emergency Siren Channel Ready"
        );
      } else if (res.status === "expo_go_local_only") {
        pushRegisteredRef.current = true;
        setNotifDenied(false);
      }
    }
  };

  const handlePaired = async (robotId: string, pairPinHash: string) => {
    const saved = await savePairedSession(robotId, pairPinHash);
    setActiveTab("dashboard");
    setSession(saved);
  };

  const handleUnpair = async () => {
    await clearPairedSession();
    setSession(null);
  };

  if (booting) {
    return (
      <View style={styles.bootWrap}>
        <ActivityIndicator size="large" color={COLORS.primary} />
      </View>
    );
  }

  if (!session) {
    return <PairScreen onPaired={handlePaired} />;
  }

  const criticalCount = events.filter((e) => e.severity === "CRITICAL").length;

  return (
    <View style={[styles.root, { paddingTop: insets.top }]}>
      <View style={styles.screenArea}>
        {activeTab === "dashboard" ? (
          <DashboardScreen
            session={session}
            robotState={robotState}
            resetCommand={resetCommand}
            latestEvent={events[0] ?? null}
            pushStatusLabel={pushStatusLabel}
            notifDenied={notifDenied}
            dndBypassGranted={dndBypassGranted}
            onEnableNotifications={() => {
              void handleEnableNotifications();
            }}
            onOpenDndSettings={() => {
              void openDndAccessSettings();
            }}
            onUnpair={handleUnpair}
            onOpenEvents={() => setActiveTab("events")}
          />
        ) : activeTab === "events" ? (
          <EventsScreen events={events} />
        ) : activeTab === "meds" ? (
          <MedicationsScreen session={session} schedules={schedules} />
        ) : (
          <ProfileScreen session={session} profile={profile} />
        )}
      </View>

      {/* Bottom Tab Bar */}
      <View style={[styles.tabBar, { paddingBottom: Math.max(insets.bottom, 8) }]}>
        <TabButton
          icon="pulse"
          label="Dashboard"
          active={activeTab === "dashboard"}
          onPress={() => setActiveTab("dashboard")}
        />
        <TabButton
          icon="notifications"
          label="Alerts"
          badgeCount={criticalCount}
          active={activeTab === "events"}
          onPress={() => setActiveTab("events")}
        />
        <TabButton
          icon="medkit"
          label="Meds"
          active={activeTab === "meds"}
          onPress={() => setActiveTab("meds")}
        />
        <TabButton
          icon="person"
          label="Profile"
          active={activeTab === "profile"}
          onPress={() => setActiveTab("profile")}
        />
      </View>
    </View>
  );
}

interface TabButtonProps {
  icon: React.ComponentProps<typeof Ionicons>["name"];
  label: string;
  active: boolean;
  badgeCount?: number;
  onPress: () => void;
}

function TabButton({
  icon,
  label,
  active,
  badgeCount = 0,
  onPress,
}: TabButtonProps) {
  const color = active ? COLORS.primary : COLORS.textMuted;
  return (
    <Pressable style={styles.tabBtn} onPress={onPress}>
      <View>
        <Ionicons name={icon} size={22} color={color} />
        {badgeCount > 0 ? (
          <View style={styles.badge}>
            <Text style={styles.badgeText}>
              {badgeCount > 9 ? "9+" : badgeCount}
            </Text>
          </View>
        ) : null}
      </View>
      <Text
        style={[styles.tabLabel, { color }]}
        numberOfLines={1}
        allowFontScaling={false}
      >
        {label}
      </Text>
    </Pressable>
  );
}

export default function App() {
  return (
    <SafeAreaProvider>
      <StatusBar style="dark" />
      <MainShell />
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  bootWrap: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: COLORS.bg,
  },
  root: { flex: 1, backgroundColor: COLORS.bg },
  screenArea: { flex: 1 },
  tabBar: {
    flexDirection: "row",
    backgroundColor: COLORS.surface,
    borderTopWidth: 1,
    borderTopColor: COLORS.border,
    paddingTop: 8,
  },
  tabBtn: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 4,
    gap: 3,
  },
  tabLabel: {
    width: "100%",
    textAlign: "center",
    fontSize: 11,
    fontWeight: "600",
  },
  badge: {
    position: "absolute",
    top: -4,
    right: -10,
    minWidth: 16,
    height: 16,
    borderRadius: 8,
    backgroundColor: COLORS.danger,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 3,
  },
  badgeText: { color: COLORS.white, fontSize: 10, fontWeight: "800" },
});