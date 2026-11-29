import React, { useEffect, useState } from "react";
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  View,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { saveElderProfile } from "../services/firebase";
import {
  DEFAULT_ELDER_PROFILE,
  type ElderProfileDoc,
  type PairedRobotSession,
} from "../types/contract";
import { COLORS } from "../theme";

interface ProfileScreenProps {
  session: PairedRobotSession;
  profile: ElderProfileDoc | null;
}

const BLOOD_TYPES = ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"];

function splitCsv(raw: string): string[] {
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

export function ProfileScreen({ session, profile }: ProfileScreenProps) {
  const [userName, setUserName] = useState(DEFAULT_ELDER_PROFILE.user_name);
  const [ageStr, setAgeStr] = useState(String(DEFAULT_ELDER_PROFILE.age));
  const [bloodType, setBloodType] = useState(DEFAULT_ELDER_PROFILE.blood_type);
  const [bloodThinners, setBloodThinners] = useState(
    DEFAULT_ELDER_PROFILE.takes_blood_thinners
  );
  const [conditionsCsv, setConditionsCsv] = useState(
    DEFAULT_ELDER_PROFILE.known_conditions.join(", ")
  );
  const [allergiesCsv, setAllergiesCsv] = useState(
    DEFAULT_ELDER_PROFILE.allergies.join(", ")
  );
  const [firstAidLoc, setFirstAidLoc] = useState(
    DEFAULT_ELDER_PROFILE.first_aid_kit_location
  );
  const [familyContact, setFamilyContact] = useState(
    DEFAULT_ELDER_PROFILE.primary_family_contact
  );
  const [digestNote, setDigestNote] = useState(
    DEFAULT_ELDER_PROFILE.daily_digest_note
  );

  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [statusBanner, setStatusBanner] = useState<{
    type: "ok" | "err";
    text: string;
  } | null>(null);

  // Sync incoming Firestore profile into form unless user has unsaved local edits
  useEffect(() => {
    if (!profile || dirty) return;
    setUserName(profile.user_name ?? DEFAULT_ELDER_PROFILE.user_name);
    setAgeStr(String(profile.age ?? DEFAULT_ELDER_PROFILE.age));
    setBloodType(profile.blood_type ?? DEFAULT_ELDER_PROFILE.blood_type);
    setBloodThinners(Boolean(profile.takes_blood_thinners));
    setConditionsCsv((profile.known_conditions ?? []).join(", "));
    setAllergiesCsv((profile.allergies ?? []).join(", "));
    setFirstAidLoc(
      profile.first_aid_kit_location ?? DEFAULT_ELDER_PROFILE.first_aid_kit_location
    );
    setFamilyContact(
      profile.primary_family_contact ?? DEFAULT_ELDER_PROFILE.primary_family_contact
    );
    setDigestNote(
      profile.daily_digest_note ?? DEFAULT_ELDER_PROFILE.daily_digest_note
    );
  }, [profile, dirty]);

  const markDirty = () => {
    if (!dirty) setDirty(true);
    if (statusBanner) setStatusBanner(null);
  };

  const handleSave = async () => {
    setStatusBanner(null);
    const parsedAge = Number(ageStr);
    if (!userName.trim()) {
      setStatusBanner({ type: "err", text: "Elder name cannot be empty." });
      return;
    }
    if (!Number.isFinite(parsedAge) || parsedAge < 1 || parsedAge > 125) {
      setStatusBanner({ type: "err", text: "Enter a valid age between 1 and 125." });
      return;
    }

    setSaving(true);
    try {
      const payload: ElderProfileDoc = {
        updated_epoch: Math.floor(Date.now() / 1000),
        user_name: userName.trim(),
        age: Math.round(parsedAge),
        blood_type: bloodType,
        takes_blood_thinners: bloodThinners,
        known_conditions: splitCsv(conditionsCsv),
        allergies: splitCsv(allergiesCsv),
        first_aid_kit_location: firstAidLoc.trim(),
        primary_family_contact: familyContact.trim(),
        daily_digest_note: digestNote.trim(),
      };
      await saveElderProfile(session.robotId, session.pairPinHash, payload);
      setDirty(false);
      setStatusBanner({
        type: "ok",
        text: "Saved to Firestore. MediBot will sync & re-warm Gemma 4 within 30 seconds.",
      });
    } catch (err) {
      setStatusBanner({
        type: "err",
        text: err instanceof Error ? err.message : "Failed to save profile.",
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <KeyboardAvoidingView
      style={styles.flex}
      behavior={Platform.OS === "ios" ? "padding" : undefined}
    >
      <ScrollView
        style={styles.container}
        contentContainerStyle={styles.content}
        keyboardShouldPersistTaps="handled"
      >
        <Text style={styles.heading}>Elder Clinical Profile</Text>
        <Text style={styles.sub}>
          Pinned directly into MediBot&apos;s offline Gemma 4 clinical prompt and RAG risk
          modifiers.
        </Text>

        {statusBanner ? (
          <View
            style={[
              styles.statusBox,
              statusBanner.type === "ok" ? styles.statusOk : styles.statusErr,
            ]}
          >
            <Ionicons
              name={statusBanner.type === "ok" ? "checkmark-circle" : "warning"}
              size={18}
              color={statusBanner.type === "ok" ? COLORS.success : COLORS.danger}
            />
            <Text
              style={[
                styles.statusText,
                {
                  color:
                    statusBanner.type === "ok" ? COLORS.success : COLORS.danger,
                },
              ]}
            >
              {statusBanner.text}
            </Text>
          </View>
        ) : null}

        <View style={styles.card}>
          <Text style={styles.label}>Elder Name</Text>
          <TextInput
            style={styles.input}
            value={userName}
            onChangeText={(t) => {
              setUserName(t);
              markDirty();
            }}
          />

          <Text style={styles.label}>Age</Text>
          <TextInput
            style={styles.input}
            keyboardType="number-pad"
            maxLength={3}
            value={ageStr}
            onChangeText={(t) => {
              setAgeStr(t.replace(/[^0-9]/g, ""));
              markDirty();
            }}
          />

          <Text style={styles.label}>Blood Type</Text>
          <View style={styles.bloodRow}>
            {BLOOD_TYPES.map((bt) => (
              <Pressable
                key={bt}
                style={[styles.btChip, bloodType === bt && styles.btChipActive]}
                onPress={() => {
                  setBloodType(bt);
                  markDirty();
                }}
              >
                <Text
                  style={[
                    styles.btChipText,
                    bloodType === bt && styles.btChipTextActive,
                  ]}
                >
                  {bt}
                </Text>
              </Pressable>
            ))}
          </View>

          <View style={styles.thinnerBox}>
            <View style={{ flex: 1 }}>
              <Text style={styles.thinnerTitle}>Takes Blood Thinners / Anticoagulants</Text>
              <Text style={styles.thinnerSub}>
                Elevates head-impact and bleeding triage priority to CRITICAL automatically.
              </Text>
            </View>
            <Switch
              value={bloodThinners}
              onValueChange={(v) => {
                setBloodThinners(v);
                markDirty();
              }}
              trackColor={{ false: COLORS.border, true: "#FCA5A5" }}
              thumbColor={bloodThinners ? COLORS.danger : "#CBD5E1"}
            />
          </View>

          <Text style={styles.label}>Chronic Conditions (comma-separated)</Text>
          <TextInput
            style={styles.input}
            placeholder="Hypertension, Type-2 Diabetes"
            placeholderTextColor={COLORS.textMuted}
            value={conditionsCsv}
            onChangeText={(t) => {
              setConditionsCsv(t);
              markDirty();
            }}
          />

          <Text style={styles.label}>Allergies (comma-separated)</Text>
          <TextInput
            style={styles.input}
            placeholder="Penicillin, Peanuts"
            placeholderTextColor={COLORS.textMuted}
            value={allergiesCsv}
            onChangeText={(t) => {
              setAllergiesCsv(t);
              markDirty();
            }}
          />

          <Text style={styles.label}>First-Aid Kit Location</Text>
          <TextInput
            style={styles.input}
            placeholder="Top drawer of the hallway cabinet"
            placeholderTextColor={COLORS.textMuted}
            value={firstAidLoc}
            onChangeText={(t) => {
              setFirstAidLoc(t);
              markDirty();
            }}
          />

          <Text style={styles.label}>Primary Family Contact</Text>
          <TextInput
            style={styles.input}
            placeholder="Sara (Daughter)"
            placeholderTextColor={COLORS.textMuted}
            value={familyContact}
            onChangeText={(t) => {
              setFamilyContact(t);
              markDirty();
            }}
          />

          <Text style={styles.label}>Daily Caregiver Note</Text>
          <TextInput
            style={[styles.input, styles.multiline]}
            multiline
            numberOfLines={3}
            placeholder="e.g. Slight knee soreness this week; remind to hydrate."
            placeholderTextColor={COLORS.textMuted}
            value={digestNote}
            onChangeText={(t) => {
              setDigestNote(t);
              markDirty();
            }}
          />

          <Pressable
            style={[styles.saveBtn, saving && { opacity: 0.6 }]}
            disabled={saving}
            onPress={handleSave}
          >
            {saving ? (
              <ActivityIndicator color={COLORS.white} />
            ) : (
              <>
                <Ionicons name="checkmark-circle" size={18} color={COLORS.white} />
                <Text style={styles.saveBtnText}>
                  {dirty ? "Save & Sync to MediBot *" : "Save & Sync to MediBot"}
                </Text>
              </>
            )}
          </Pressable>
        </View>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1, backgroundColor: COLORS.bg },
  container: { flex: 1, backgroundColor: COLORS.bg },
  content: { padding: 16, paddingBottom: 40 },
  heading: { fontSize: 20, fontWeight: "800", color: COLORS.textPrimary },
  sub: { fontSize: 13, color: COLORS.textSecondary, marginTop: 4, marginBottom: 14 },
  statusBox: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    padding: 12,
    borderRadius: 10,
    borderWidth: 1,
    marginBottom: 14,
  },
  statusOk: { backgroundColor: COLORS.successSoft, borderColor: "#A7F3D0" },
  statusErr: { backgroundColor: COLORS.dangerSoft, borderColor: "#FECACA" },
  statusText: { flex: 1, fontSize: 13, fontWeight: "600" },
  card: {
    backgroundColor: COLORS.surface,
    borderRadius: 16,
    padding: 16,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  label: {
    fontSize: 13,
    fontWeight: "600",
    color: COLORS.textPrimary,
    marginTop: 12,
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
  multiline: { minHeight: 76, textAlignVertical: "top" },
  bloodRow: { flexDirection: "row", flexWrap: "wrap", gap: 8 },
  btChip: {
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 8,
    backgroundColor: COLORS.surfaceMuted,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  btChipActive: { backgroundColor: COLORS.primary, borderColor: COLORS.primary },
  btChipText: { fontSize: 13, fontWeight: "700", color: COLORS.textSecondary },
  btChipTextActive: { color: COLORS.white },
  thinnerBox: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
    marginTop: 14,
    padding: 12,
    borderRadius: 12,
    backgroundColor: COLORS.dangerSoft,
    borderWidth: 1,
    borderColor: "#FECACA",
  },
  thinnerTitle: { fontSize: 13, fontWeight: "800", color: COLORS.danger },
  thinnerSub: { fontSize: 12, color: COLORS.textSecondary, marginTop: 2, lineHeight: 16 },
  saveBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 8,
    backgroundColor: COLORS.primary,
    borderRadius: 12,
    paddingVertical: 14,
    marginTop: 20,
  },
  saveBtnText: { fontSize: 15, fontWeight: "700", color: COLORS.white },
});