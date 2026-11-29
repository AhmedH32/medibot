import React, { useEffect, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { sendRemoteResetCommand } from "../services/firebase";
import {
  DEAD_MAN_OFFLINE_THRESHOLD_SEC,
  type CloudEventDoc,
  type PairedRobotSession,
  type ResetCommandDoc,
  type ResetCommandType,
  type RobotModeString,
  type RobotStateDoc,
} from "../types/contract";
import { COLORS } from "../theme";

interface DashboardScreenProps {
  session: PairedRobotSession;
  robotState: RobotStateDoc | null;
  resetCommand: ResetCommandDoc | null;
  latestEvent: CloudEventDoc | null;
  pushStatusLabel: string;
  notifDenied: boolean;
  dndBypassGranted: boolean | null;
  onEnableNotifications: () => void;
  onOpenDndSettings: () => void;
  onUnpair: () => void;
  onOpenEvents: () => void;
}

const MODE_LABELS: Record<RobotModeString, { label: string; color: string; bg: string }> = {
  PROVISIONING: { label: "Setting Up", color: COLORS.primary, bg: COLORS.primarySoft },
  IDLE_STANDBY: { label: "Standby", color: COLORS.textSecondary, bg: COLORS.surfaceMuted },
  SAFE_FOLLOWING: { label: "Following", color: COLORS.success, bg: COLORS.successSoft },
  ACTIVE_DIALOGUE: { label: "In Conversation", color: COLORS.primary, bg: COLORS.primarySoft },
  MEDICATION_CHECK: { label: "Medication Reminder", color: COLORS.warning, bg: COLORS.warningSoft },
  CLOSED_DOOR_WATCH: { label: "Checking Door", color: COLORS.warning, bg: COLORS.warningSoft },
  CRITICAL_MEDICAL_HOLD: { label: "Medical Alert Hold", color: COLORS.danger, bg: COLORS.dangerSoft },
  VOCAL_TRIAGE_CHECK: { label: "Safety Voice Check", color: COLORS.warning, bg: COLORS.warningSoft },
  FALL_VERIFYING: { label: "Checking Safety...", color: COLORS.danger, bg: COLORS.dangerSoft },
  EMERGENCY_FALL_LOCK: { label: "Fall Emergency Lock", color: COLORS.danger, bg: COLORS.dangerSoft },
};

function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return `${m}m ${rem}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

export function DashboardScreen({
  session,
  robotState,
  resetCommand,
  latestEvent,
  pushStatusLabel,
  notifDenied,
  dndBypassGranted,
  onEnableNotifications,
  onOpenDndSettings,
  onUnpair,
  onOpenEvents,
}: DashboardScreenProps) {
  const [nowEpoch, setNowEpoch] = useState(() => Math.floor(Date.now() / 1000));
  const [pinModalOpen, setPinModalOpen] = useState(false);
  const [candidatePin, setCandidatePin] = useState("");
  const [sendingReset, setSendingReset] = useState(false);
  const [resetError, setResetError] = useState<string | null>(null);

  useEffect(() => {
    const id = setInterval(() => {
      setNowEpoch(Math.floor(Date.now() / 1000));
    }, 1000);
    return () => clearInterval(id);
  }, []);

  const pingAgeSec = robotState
    ? Math.max(0, nowEpoch - Math.floor(robotState.last_ping_epoch))
    : null;
  const isOffline =
    pingAgeSec !== null && pingAgeSec > DEAD_MAN_OFFLINE_THRESHOLD_SEC;

  const currentMode = robotState?.current_mode ?? "IDLE_STANDBY";
  const modeMeta = MODE_LABELS[currentMode] ?? {
    label: "Monitoring",
    color: COLORS.textSecondary,
    bg: COLORS.surfaceMuted,
  };

  const isEmergencyFall = currentMode === "EMERGENCY_FALL_LOCK";
  const isCriticalHold = currentMode === "CRITICAL_MEDICAL_HOLD";
  const needsReset = isEmergencyFall || isCriticalHold;

  const batteryPct = robotState?.battery_pct ?? 0;
  const batteryColor =
    batteryPct <= 20
      ? COLORS.danger
      : batteryPct <= 40
      ? COLORS.warning
      : COLORS.success;

  const handleConfirmReset = async () => {
    setResetError(null);
    const cleanPin = candidatePin.trim();
    if (!/^\d{6}$/.test(cleanPin)) {
      setResetError("Enter your 6-digit family pairing PIN.");
      return;
    }

    const commandType: ResetCommandType = isEmergencyFall
      ? "RESET_EMERGENCY_FALL_LOCK"
      : "CLEAR_CRITICAL_MEDICAL_HOLD";

    setSendingReset(true);
    try {
      await sendRemoteResetCommand(
        session.robotId,
        cleanPin,
        session.deviceId,
        commandType
      );
      setCandidatePin("");
      setPinModalOpen(false);
    } catch (err) {
      setResetError(
        err instanceof Error ? err.message : "Failed to send unlock request."
      );
    } finally {
      setSendingReset(false);
    }
  };

  const confirmUnpair = () => {
    Alert.alert(
      "Switch / Unpair Robot?",
      `Disconnect this phone from ${session.robotId} and return to setup?`,
      [
        { text: "Cancel", style: "cancel" },
        { text: "Unpair", style: "destructive", onPress: onUnpair },
      ]
    );
  };

  return (
    <ScrollView
      style={styles.container}
      contentContainerStyle={styles.content}
    >
      {/* Header Row */}
      <View style={styles.headerRow}>
        <View>
          <Text style={styles.eyebrow}>PAIRED ROBOT</Text>
          <Text style={styles.robotTitle}>{session.robotId}</Text>
        </View>
        <Pressable style={styles.unpairBtn} onPress={confirmUnpair}>
          <Ionicons name="log-out-outline" size={18} color={COLORS.textSecondary} />
          <Text style={styles.unpairText}>Switch</Text>
        </Pressable>
      </View>

      {/* Connectivity Card */}
      {robotState === null ? (
        <View style={[styles.banner, styles.bannerNeutral]}>
          <Ionicons name="radio" size={22} color={COLORS.primary} />
          <View style={styles.bannerBody}>
            <Text style={styles.bannerTitle}>Waiting for MediBot</Text>
            <Text style={styles.bannerSub}>
              Power on MediBot and make sure it is connected to home Wi-Fi to see live updates.
            </Text>
          </View>
        </View>
      ) : isOffline ? (
        <View style={[styles.banner, styles.bannerDanger]}>
          <Ionicons name="warning" size={24} color={COLORS.danger} />
          <View style={styles.bannerBody}>
            <Text style={[styles.bannerTitle, { color: COLORS.danger }]}>
              MediBot Offline
            </Text>
            <Text style={styles.bannerSub}>
              No update received for {formatDuration(pingAgeSec ?? 0)}. Please check MediBot&apos;s
              battery or home Wi-Fi connection.
            </Text>
          </View>
        </View>
      ) : (
        <View style={[styles.banner, styles.bannerSuccess]}>
          <Ionicons name="shield-checkmark" size={22} color={COLORS.success} />
          <View style={styles.bannerBody}>
            <Text style={[styles.bannerTitle, { color: COLORS.success }]}>
              MediBot Online &amp; Monitoring
            </Text>
            <Text style={styles.bannerSub}>
              Last check-in {formatDuration(pingAgeSec ?? 0)} ago • Offline monitoring active
            </Text>
          </View>
        </View>
      )}

      {/* 1-Tap Notification Permission Recovery Banner */}
      {notifDenied ? (
        <View style={styles.notifCard}>
          <View style={styles.dndHeader}>
            <Ionicons name="notifications-off" size={20} color={COLORS.danger} />
            <Text style={[styles.dndTitle, { color: COLORS.danger }]}>
              Emergency Notifications Disabled
            </Text>
          </View>
          <Text style={styles.dndDesc}>
            MediBot cannot alert you about falls or missed medications until notifications are
            enabled for this app.
          </Text>
          <Pressable style={styles.notifBtn} onPress={onEnableNotifications}>
            <Ionicons name="notifications" size={16} color={COLORS.white} />
            <Text style={styles.dndBtnText}>Enable Emergency Notifications</Text>
          </Pressable>
        </View>
      ) : dndBypassGranted === false ? (
        <View style={styles.dndCard}>
          <View style={styles.dndHeader}>
            <Ionicons name="volume-high" size={20} color={COLORS.warning} />
            <Text style={styles.dndTitle}>Allow Emergency Siren Under DND</Text>
          </View>
          <Text style={styles.dndDesc}>
            Grant Do Not Disturb access so fall emergencies can sound the siren even when
            your phone is muted overnight.
          </Text>
          <Pressable style={styles.dndBtn} onPress={onOpenDndSettings}>
            <Ionicons name="settings-outline" size={16} color={COLORS.white} />
            <Text style={styles.dndBtnText}>Enable DND Override (1 Tap)</Text>
          </Pressable>
        </View>
      ) : null}

      {/* Emergency Lock & Remote Caregiver Reset Banner */}
      {needsReset ? (
        <View style={styles.emergencyCard}>
          <View style={styles.emergencyHeader}>
            <Ionicons name="warning" size={24} color={COLORS.white} />
            <Text style={styles.emergencyHeading}>
              {isEmergencyFall
                ? "EMERGENCY FALL LOCK ACTIVE"
                : "URGENT MEDICAL HOLD ACTIVE"}
            </Text>
          </View>
          <Text style={styles.emergencyDesc}>
            {isEmergencyFall
              ? "MediBot locked its wheels after detecting a fall. Please verify your loved one is safe before unlocking."
              : "MediBot flagged an urgent spoken symptom and is staying stationary while keeping voice assistance active."}
          </Text>

          {resetCommand && resetCommand.status === "PENDING" ? (
            <View style={styles.pendingPill}>
              <ActivityIndicator size="small" color={COLORS.white} />
              <Text style={styles.pendingPillText}>
                Unlock request sent — waiting for MediBot...
              </Text>
            </View>
          ) : null}

          {resetCommand && resetCommand.status === "REJECTED" ? (
            <Text style={styles.rejectedHint}>
              Last unlock attempt was rejected (incorrect PIN).
            </Text>
          ) : null}

          <Pressable
            style={styles.unlockBtn}
            onPress={() => {
              setResetError(null);
              setCandidatePin("");
              setPinModalOpen(true);
            }}
          >
            <Ionicons name="shield-checkmark" size={18} color={COLORS.danger} />
            <Text style={styles.unlockBtnText}>
              {isEmergencyFall ? "Clear Fall Lock (PIN)" : "Acknowledge & Resume (PIN)"}
            </Text>
          </Pressable>
        </View>
      ) : null}

      {/* 2x2 Telemetry Grid */}
      <View style={styles.grid}>
        <View style={styles.tile}>
          <Text style={styles.tileLabel}>Status</Text>
          <View style={[styles.modePill, { backgroundColor: modeMeta.bg }]}>
            <Text style={[styles.modePillText, { color: modeMeta.color }]}>
              {modeMeta.label}
            </Text>
          </View>
        </View>

        <View style={styles.tile}>
          <Text style={styles.tileLabel}>Battery</Text>
          <Text style={[styles.tileValue, { color: batteryColor }]}>
            {robotState ? `${batteryPct}%` : "--"}
          </Text>
          <View style={styles.barTrack}>
            <View
              style={[
                styles.barFill,
                {
                  width: `${Math.max(0, Math.min(100, batteryPct))}%`,
                  backgroundColor: batteryColor,
                },
              ]}
            />
          </View>
        </View>

        <View style={styles.tile}>
          <Text style={styles.tileLabel}>Presence</Text>
          <View style={styles.rowCenter}>
            <Ionicons
              name={robotState?.user_visible ? "eye" : "eye-off"}
              size={18}
              color={robotState?.user_visible ? COLORS.success : COLORS.textMuted}
            />
            <Text style={styles.tileValueSm}>
              {robotState
                ? robotState.user_visible
                  ? "In View"
                  : "Not in View"
                : "--"}
            </Text>
          </View>
        </View>

        <View style={styles.tile}>
          <Text style={styles.tileLabel}>Clearance &amp; Drive</Text>
          <Text style={styles.tileValueSm}>
            {robotState ? `${robotState.sonar_min_cm} cm` : "--"}
          </Text>
          <Text
            style={[
              styles.tileSub,
              robotState?.motor_stalled && { color: COLORS.danger, fontWeight: "700" },
            ]}
          >
            {robotState
              ? robotState.motor_stalled
                ? "Wheel Obstruction Detected"
                : "Drive Ready"
              : "No data yet"}
          </Text>
        </View>
      </View>

      {/* Latest Event Preview */}
      <Pressable style={styles.card} onPress={onOpenEvents}>
        <View style={styles.cardHeaderRow}>
          <Text style={styles.cardTitle}>Latest Activity</Text>
          <Text style={styles.linkText}>View All →</Text>
        </View>
        {latestEvent ? (
          <View style={styles.eventPreview}>
            <View
              style={[
                styles.sevDot,
                {
                  backgroundColor:
                    latestEvent.severity === "CRITICAL"
                      ? COLORS.danger
                      : latestEvent.severity === "ADVISORY"
                      ? COLORS.warning
                      : COLORS.primary,
                },
              ]}
            />
            <View style={{ flex: 1 }}>
              <Text style={styles.eventTitle}>{latestEvent.title}</Text>
              <Text style={styles.eventSummary} numberOfLines={2}>
                {latestEvent.summary}
              </Text>
            </View>
          </View>
        ) : (
          <Text style={styles.emptyText}>No activity logged yet.</Text>
        )}
      </Pressable>

      {/* Notification Transport Pill */}
      <View style={styles.metaFooter}>
        <Ionicons name="notifications" size={16} color={COLORS.textSecondary} />
        <Text style={styles.metaFooterText}>{pushStatusLabel}</Text>
      </View>

      {/* PIN Confirmation Modal */}
      <Modal
        visible={pinModalOpen}
        transparent
        animationType="fade"
        onRequestClose={() => setPinModalOpen(false)}
      >
        <View style={styles.modalBackdrop}>
          <View style={styles.modalCard}>
            <Text style={styles.modalTitle}>Caregiver PIN Verification</Text>
            <Text style={styles.modalSub}>
              Enter your 6-digit family pairing PIN to unlock MediBot remotely.
            </Text>

            {resetError ? <Text style={styles.modalErr}>{resetError}</Text> : null}

            <TextInput
              style={styles.pinInput}
              placeholder="6-digit PIN"
              placeholderTextColor={COLORS.textMuted}
              keyboardType="number-pad"
              maxLength={6}
              secureTextEntry
              autoFocus
              value={candidatePin}
              onChangeText={(t) => setCandidatePin(t.replace(/[^0-9]/g, ""))}
            />

            <View style={styles.modalActions}>
              <Pressable
                style={styles.modalCancelBtn}
                onPress={() => setPinModalOpen(false)}
              >
                <Text style={styles.modalCancelText}>Cancel</Text>
              </Pressable>
              <Pressable
                style={[styles.modalConfirmBtn, sendingReset && { opacity: 0.6 }]}
                disabled={sendingReset}
                onPress={handleConfirmReset}
              >
                {sendingReset ? (
                  <ActivityIndicator color={COLORS.white} />
                ) : (
                  <Text style={styles.modalConfirmText}>Unlock</Text>
                )}
              </Pressable>
            </View>
          </View>
        </View>
      </Modal>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: COLORS.bg },
  content: { padding: 16, paddingBottom: 32 },
  headerRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 14,
  },
  eyebrow: { fontSize: 11, fontWeight: "700", color: COLORS.textMuted, letterSpacing: 1 },
  robotTitle: { fontSize: 22, fontWeight: "800", color: COLORS.textPrimary },
  unpairBtn: {
    flexDirection: "row",
    alignItems: "center",
    gap: 5,
    paddingHorizontal: 12,
    paddingVertical: 8,
    backgroundColor: COLORS.surface,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  unpairText: { fontSize: 13, fontWeight: "600", color: COLORS.textSecondary },
  banner: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
    padding: 14,
    borderRadius: 14,
    borderWidth: 1,
    marginBottom: 14,
  },
  bannerNeutral: { backgroundColor: COLORS.primarySoft, borderColor: "#BFDBFE" },
  bannerSuccess: { backgroundColor: COLORS.successSoft, borderColor: "#A7F3D0" },
  bannerDanger: { backgroundColor: COLORS.dangerSoft, borderColor: "#FECACA" },
  bannerBody: { flex: 1 },
  bannerTitle: { fontSize: 14, fontWeight: "800", color: COLORS.textPrimary },
  bannerSub: { fontSize: 12, color: COLORS.textSecondary, marginTop: 2, lineHeight: 17 },
  notifCard: {
    backgroundColor: COLORS.dangerSoft,
    borderColor: "#FECACA",
    borderWidth: 1,
    borderRadius: 14,
    padding: 14,
    marginBottom: 14,
  },
  notifBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 6,
    backgroundColor: COLORS.danger,
    borderRadius: 10,
    paddingVertical: 10,
    marginTop: 10,
  },
  dndCard: {
    backgroundColor: COLORS.warningSoft,
    borderColor: "#FDE68A",
    borderWidth: 1,
    borderRadius: 14,
    padding: 14,
    marginBottom: 14,
  },
  dndHeader: { flexDirection: "row", alignItems: "center", gap: 8 },
  dndTitle: { fontSize: 14, fontWeight: "800", color: COLORS.textPrimary, flex: 1 },
  dndDesc: { fontSize: 12, color: COLORS.textSecondary, marginTop: 6, lineHeight: 17 },
  dndBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 6,
    backgroundColor: COLORS.warning,
    borderRadius: 10,
    paddingVertical: 10,
    marginTop: 10,
  },
  dndBtnText: { fontSize: 13, fontWeight: "800", color: COLORS.white },
  emergencyCard: {
    backgroundColor: COLORS.danger,
    borderRadius: 16,
    padding: 16,
    marginBottom: 14,
  },
  emergencyHeader: { flexDirection: "row", alignItems: "center", gap: 8 },
  emergencyHeading: { fontSize: 16, fontWeight: "900", color: COLORS.white, flex: 1 },
  emergencyDesc: {
    fontSize: 13,
    color: "#FEE2E2",
    marginTop: 8,
    lineHeight: 19,
  },
  pendingPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    backgroundColor: "rgba(0,0,0,0.22)",
    borderRadius: 8,
    padding: 10,
    marginTop: 10,
  },
  pendingPillText: { color: COLORS.white, fontSize: 12, fontWeight: "600" },
  rejectedHint: {
    color: "#FEF08A",
    fontSize: 12,
    fontWeight: "700",
    marginTop: 8,
  },
  unlockBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 8,
    backgroundColor: COLORS.white,
    borderRadius: 11,
    paddingVertical: 12,
    marginTop: 14,
  },
  unlockBtnText: { fontSize: 14, fontWeight: "800", color: COLORS.danger },
  grid: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 12,
    marginBottom: 14,
  },
  tile: {
    width: "48%",
    backgroundColor: COLORS.surface,
    borderRadius: 14,
    padding: 14,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  tileLabel: {
    fontSize: 12,
    fontWeight: "600",
    color: COLORS.textSecondary,
    marginBottom: 8,
  },
  tileValue: { fontSize: 24, fontWeight: "800", color: COLORS.textPrimary },
  tileValueSm: { fontSize: 16, fontWeight: "700", color: COLORS.textPrimary },
  tileSub: { fontSize: 12, color: COLORS.textSecondary, marginTop: 4 },
  rowCenter: { flexDirection: "row", alignItems: "center", gap: 6 },
  modePill: {
    alignSelf: "flex-start",
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 8,
  },
  modePillText: { fontSize: 13, fontWeight: "800" },
  barTrack: {
    height: 6,
    backgroundColor: COLORS.surfaceMuted,
    borderRadius: 3,
    overflow: "hidden",
    marginTop: 8,
  },
  barFill: { height: 6, borderRadius: 3 },
  card: {
    backgroundColor: COLORS.surface,
    borderRadius: 14,
    padding: 16,
    borderWidth: 1,
    borderColor: COLORS.border,
    marginBottom: 14,
  },
  cardHeaderRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 10,
  },
  cardTitle: { fontSize: 15, fontWeight: "700", color: COLORS.textPrimary },
  linkText: { fontSize: 13, fontWeight: "700", color: COLORS.primary },
  eventPreview: { flexDirection: "row", gap: 10, alignItems: "flex-start" },
  sevDot: { width: 10, height: 10, borderRadius: 5, marginTop: 5 },
  eventTitle: { fontSize: 14, fontWeight: "700", color: COLORS.textPrimary },
  eventSummary: { fontSize: 13, color: COLORS.textSecondary, marginTop: 2, lineHeight: 18 },
  emptyText: { fontSize: 13, color: COLORS.textMuted },
  metaFooter: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 10,
    backgroundColor: COLORS.surfaceMuted,
    borderRadius: 10,
  },
  metaFooterText: { fontSize: 12, color: COLORS.textSecondary, flex: 1 },
  modalBackdrop: {
    flex: 1,
    backgroundColor: "rgba(15,23,42,0.55)",
    justifyContent: "center",
    padding: 20,
  },
  modalCard: {
    backgroundColor: COLORS.surface,
    borderRadius: 16,
    padding: 20,
  },
  modalTitle: { fontSize: 18, fontWeight: "800", color: COLORS.textPrimary },
  modalSub: { fontSize: 13, color: COLORS.textSecondary, marginTop: 6, lineHeight: 18 },
  modalErr: {
    fontSize: 13,
    color: COLORS.danger,
    fontWeight: "600",
    marginTop: 10,
  },
  pinInput: {
    backgroundColor: COLORS.surfaceMuted,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 10,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 18,
    letterSpacing: 6,
    textAlign: "center",
    marginTop: 14,
    color: COLORS.textPrimary,
  },
  modalActions: {
    flexDirection: "row",
    justifyContent: "flex-end",
    gap: 10,
    marginTop: 18,
  },
  modalCancelBtn: {
    paddingHorizontal: 16,
    paddingVertical: 11,
    borderRadius: 10,
    backgroundColor: COLORS.surfaceMuted,
  },
  modalCancelText: { fontSize: 14, fontWeight: "700", color: COLORS.textSecondary },
  modalConfirmBtn: {
    paddingHorizontal: 18,
    paddingVertical: 11,
    borderRadius: 10,
    backgroundColor: COLORS.danger,
  },
  modalConfirmText: { fontSize: 14, fontWeight: "700", color: COLORS.white },
});