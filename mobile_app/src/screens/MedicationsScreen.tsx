import React, { useState } from "react";
import {
  ActivityIndicator,
  Alert,
  FlatList,
  Modal,
  Pressable,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  View,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { saveMedSchedules } from "../services/firebase";
import type {
  MedicationScheduleItem,
  PairedRobotSession,
} from "../types/contract";
import { COLORS } from "../theme";

interface MedicationsScreenProps {
  session: PairedRobotSession;
  schedules: MedicationScheduleItem[];
}

export function MedicationsScreen({
  session,
  schedules,
}: MedicationsScreenProps) {
  const [modalOpen, setModalOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [medName, setMedName] = useState("");
  const [dosage, setDosage] = useState("");
  const [time24h, setTime24h] = useState("09:00");
  const [timeoutSec, setTimeoutSec] = useState("180");
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const openCreateModal = () => {
    setEditingId(null);
    setMedName("");
    setDosage("");
    setTime24h("09:00");
    setTimeoutSec("180");
    setFormError(null);
    setModalOpen(true);
  };

  const openEditModal = (item: MedicationScheduleItem) => {
    setEditingId(item.schedule_id);
    setMedName(item.medication_name);
    setDosage(item.dosage_instructions);
    setTime24h(item.scheduled_time_24h);
    setTimeoutSec(String(item.verification_timeout_sec));
    setFormError(null);
    setModalOpen(true);
  };

  const persistSorted = async (nextList: MedicationScheduleItem[]) => {
    const sorted = [...nextList].sort((a, b) =>
      a.scheduled_time_24h.localeCompare(b.scheduled_time_24h)
    );
    await saveMedSchedules(session.robotId, session.pairPinHash, sorted);
  };

  const handleSave = async () => {
    setFormError(null);
    const cleanName = medName.trim();
    const cleanDosage = dosage.trim();
    const cleanTime = time24h.trim();
    const parsedTimeout = Number(timeoutSec);

    if (!cleanName) {
      setFormError("Medication name is required.");
      return;
    }
    if (!/^([01]\d|2[0-3]):([0-5]\d)$/.test(cleanTime)) {
      setFormError("Time must use 24-hour HH:MM format (e.g., 09:00 or 20:30).");
      return;
    }
    if (!Number.isFinite(parsedTimeout) || parsedTimeout < 30 || parsedTimeout > 1800) {
      setFormError("Verification timeout must be between 30 and 1800 seconds.");
      return;
    }

    setSaving(true);
    try {
      let nextList: MedicationScheduleItem[];
      if (editingId) {
        nextList = schedules.map((s) =>
          s.schedule_id === editingId
            ? {
                ...s,
                medication_name: cleanName,
                dosage_instructions: cleanDosage || "Take as prescribed",
                scheduled_time_24h: cleanTime,
                verification_timeout_sec: Math.round(parsedTimeout),
              }
            : s
        );
      } else {
        const created: MedicationScheduleItem = {
          schedule_id: `med_${Date.now().toString(36)}`,
          medication_name: cleanName,
          dosage_instructions: cleanDosage || "Take as prescribed",
          scheduled_time_24h: cleanTime,
          enabled: true,
          verification_timeout_sec: Math.round(parsedTimeout),
        };
        nextList = [...schedules, created];
      }
      await persistSorted(nextList);
      setModalOpen(false);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Failed to save schedule.");
    } finally {
      setSaving(false);
    }
  };

  const handleToggle = async (item: MedicationScheduleItem, enabled: boolean) => {
    try {
      const nextList = schedules.map((s) =>
        s.schedule_id === item.schedule_id ? { ...s, enabled } : s
      );
      await persistSorted(nextList);
    } catch (err) {
      Alert.alert(
        "Sync Failed",
        err instanceof Error ? err.message : "Could not update schedule."
      );
    }
  };

  const handleDelete = (item: MedicationScheduleItem) => {
    Alert.alert(
      "Delete Medication?",
      `Remove "${item.medication_name}" (${item.scheduled_time_24h})?`,
      [
        { text: "Cancel", style: "cancel" },
        {
          text: "Delete",
          style: "destructive",
          onPress: async () => {
            try {
              await persistSorted(
                schedules.filter((s) => s.schedule_id !== item.schedule_id)
              );
            } catch (err) {
              Alert.alert(
                "Delete Failed",
                err instanceof Error ? err.message : "Could not delete schedule."
              );
            }
          },
        },
      ]
    );
  };

  return (
    <View style={styles.container}>
      <View style={styles.topBar}>
        <View style={styles.topBarText}>
          <Text style={styles.heading}>Medication Alarms</Text>
          <Text style={styles.sub}>
            MediBot announces due doses &amp; verifies intake via pose vision.
          </Text>
        </View>
        <Pressable style={styles.addBtn} onPress={openCreateModal}>
          <Ionicons name="add" size={20} color={COLORS.white} />
          <Text style={styles.addBtnText}>Add</Text>
        </Pressable>
      </View>

      <FlatList
        data={schedules}
        keyExtractor={(item) => item.schedule_id}
        contentContainerStyle={styles.listContent}
        renderItem={({ item }) => (
          <View style={[styles.card, !item.enabled && styles.cardDisabled]}>
            <View style={styles.cardMain}>
              <View style={styles.timeBadge}>
                <Text style={styles.timeText}>{item.scheduled_time_24h}</Text>
              </View>
              <View style={{ flex: 1 }}>
                <Text style={styles.medTitle}>{item.medication_name}</Text>
                <Text style={styles.dosageText}>{item.dosage_instructions}</Text>
                <Text style={styles.timeoutText}>
                  Vision verification window: {item.verification_timeout_sec}s
                </Text>
              </View>
              <Switch
                value={item.enabled}
                onValueChange={(val) => handleToggle(item, val)}
                trackColor={{ false: COLORS.border, true: "#93C5FD" }}
                thumbColor={item.enabled ? COLORS.primary : "#CBD5E1"}
              />
            </View>

            <View style={styles.actionRow}>
              <Pressable
                style={styles.smallBtn}
                onPress={() => openEditModal(item)}
              >
                <Ionicons name="create-outline" size={16} color={COLORS.primary} />
                <Text style={[styles.smallBtnText, { color: COLORS.primary }]}>Edit</Text>
              </Pressable>
              <Pressable
                style={styles.smallBtn}
                onPress={() => handleDelete(item)}
              >
                <Ionicons name="trash-outline" size={16} color={COLORS.danger} />
                <Text style={[styles.smallBtnText, { color: COLORS.danger }]}>Delete</Text>
              </Pressable>
            </View>
          </View>
        )}
        ListEmptyComponent={
          <View style={styles.emptyBox}>
            <Ionicons name="medkit" size={36} color={COLORS.textMuted} />
            <Text style={styles.emptyTitle}>No medications scheduled</Text>
            <Text style={styles.emptySub}>
              Tap &quot;Add&quot; to create your first daily medication reminder.
            </Text>
          </View>
        }
      />

      {/* Add / Edit Modal */}
      <Modal
        visible={modalOpen}
        transparent
        animationType="slide"
        onRequestClose={() => setModalOpen(false)}
      >
        <View style={styles.modalBackdrop}>
          <View style={styles.modalCard}>
            <Text style={styles.modalTitle}>
              {editingId ? "Edit Medication" : "Add Medication Schedule"}
            </Text>

            {formError ? <Text style={styles.errText}>{formError}</Text> : null}

            <Text style={styles.label}>Medication Name</Text>
            <TextInput
              style={styles.input}
              placeholder="e.g. Concor 5mg"
              placeholderTextColor={COLORS.textMuted}
              value={medName}
              onChangeText={setMedName}
            />

            <Text style={styles.label}>Dosage Instructions</Text>
            <TextInput
              style={styles.input}
              placeholder="e.g. 1 tablet with water after breakfast"
              placeholderTextColor={COLORS.textMuted}
              value={dosage}
              onChangeText={setDosage}
            />

            <View style={styles.row2}>
              <View style={{ flex: 1 }}>
                <Text style={styles.label}>Time (24h HH:MM)</Text>
                <TextInput
                  style={styles.input}
                  placeholder="09:00"
                  placeholderTextColor={COLORS.textMuted}
                  maxLength={5}
                  value={time24h}
                  onChangeText={setTime24h}
                />
              </View>
              <View style={{ flex: 1 }}>
                <Text style={styles.label}>Timeout (sec)</Text>
                <TextInput
                  style={styles.input}
                  placeholder="180"
                  placeholderTextColor={COLORS.textMuted}
                  keyboardType="number-pad"
                  maxLength={4}
                  value={timeoutSec}
                  onChangeText={(t) => setTimeoutSec(t.replace(/[^0-9]/g, ""))}
                />
              </View>
            </View>

            <View style={styles.modalActions}>
              <Pressable
                style={styles.cancelBtn}
                onPress={() => setModalOpen(false)}
              >
                <Text style={styles.cancelText}>Cancel</Text>
              </Pressable>
              <Pressable
                style={[styles.saveBtn, saving && { opacity: 0.6 }]}
                disabled={saving}
                onPress={handleSave}
              >
                {saving ? (
                  <ActivityIndicator color={COLORS.white} />
                ) : (
                  <Text style={styles.saveText}>Save Schedule</Text>
                )}
              </Pressable>
            </View>
          </View>
        </View>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: COLORS.bg },
  topBar: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    padding: 16,
    backgroundColor: COLORS.surface,
    borderBottomWidth: 1,
    borderBottomColor: COLORS.border,
    gap: 12,
  },
  topBarText: { flex: 1, flexShrink: 1 },
  heading: { fontSize: 18, fontWeight: "800", color: COLORS.textPrimary },
  sub: { fontSize: 12, color: COLORS.textSecondary, marginTop: 2, lineHeight: 17 },
  addBtn: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    backgroundColor: COLORS.primary,
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
    flexShrink: 0,
  },
  addBtnText: { fontSize: 14, fontWeight: "700", color: COLORS.white },
  listContent: { padding: 16, gap: 12, paddingBottom: 32 },
  card: {
    backgroundColor: COLORS.surface,
    borderRadius: 14,
    padding: 14,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  cardDisabled: { opacity: 0.55 },
  cardMain: { flexDirection: "row", alignItems: "center", gap: 12 },
  timeBadge: {
    backgroundColor: COLORS.primarySoft,
    paddingHorizontal: 10,
    paddingVertical: 8,
    borderRadius: 10,
  },
  timeText: { fontSize: 16, fontWeight: "800", color: COLORS.primary },
  medTitle: { fontSize: 15, fontWeight: "700", color: COLORS.textPrimary },
  dosageText: { fontSize: 13, color: COLORS.textSecondary, marginTop: 2 },
  timeoutText: { fontSize: 11, color: COLORS.textMuted, marginTop: 3 },
  actionRow: {
    flexDirection: "row",
    justifyContent: "flex-end",
    gap: 16,
    marginTop: 12,
    paddingTop: 10,
    borderTopWidth: 1,
    borderTopColor: COLORS.surfaceMuted,
  },
  smallBtn: { flexDirection: "row", alignItems: "center", gap: 4 },
  smallBtnText: { fontSize: 13, fontWeight: "700" },
  emptyBox: { alignItems: "center", paddingTop: 64, paddingHorizontal: 32 },
  emptyTitle: { fontSize: 16, fontWeight: "700", color: COLORS.textPrimary, marginTop: 12 },
  emptySub: { fontSize: 13, color: COLORS.textSecondary, textAlign: "center", marginTop: 4 },
  modalBackdrop: {
    flex: 1,
    backgroundColor: "rgba(15,23,42,0.55)",
    justifyContent: "center",
    padding: 20,
  },
  modalCard: { backgroundColor: COLORS.surface, borderRadius: 16, padding: 20 },
  modalTitle: { fontSize: 18, fontWeight: "800", color: COLORS.textPrimary, marginBottom: 6 },
  errText: { color: COLORS.danger, fontSize: 13, fontWeight: "600", marginVertical: 6 },
  label: {
    fontSize: 13,
    fontWeight: "600",
    color: COLORS.textPrimary,
    marginTop: 10,
    marginBottom: 6,
  },
  input: {
    backgroundColor: COLORS.surfaceMuted,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 15,
    color: COLORS.textPrimary,
  },
  row2: { flexDirection: "row", gap: 12 },
  modalActions: {
    flexDirection: "row",
    justifyContent: "flex-end",
    gap: 10,
    marginTop: 18,
  },
  cancelBtn: {
    paddingHorizontal: 16,
    paddingVertical: 11,
    borderRadius: 10,
    backgroundColor: COLORS.surfaceMuted,
  },
  cancelText: { fontSize: 14, fontWeight: "700", color: COLORS.textSecondary },
  saveBtn: {
    paddingHorizontal: 18,
    paddingVertical: 11,
    borderRadius: 10,
    backgroundColor: COLORS.primary,
  },
  saveText: { fontSize: 14, fontWeight: "700", color: COLORS.white },
});