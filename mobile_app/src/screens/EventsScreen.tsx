import React, { useMemo, useState } from "react";
import {
  FlatList,
  Pressable,
  StyleSheet,
  Text,
  View,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import type { CloudEventDoc, EventSeverity } from "../types/contract";
import { COLORS } from "../theme";

interface EventsScreenProps {
  events: CloudEventDoc[];
}

type FilterOption = "ALL" | EventSeverity;

const CATEGORY_LABELS: Record<string, string> = {
  FALL_CONFIRMED: "Fall Emergency",
  RECOVERED_FALL_DETECTED: "Fall Check-In",
  EMERGENCY_CLEARED: "All Clear",
  CRITICAL_SYMPTOM_TRIAGE: "Urgent Medical",
  FIRST_AID_ASSIST: "First-Aid Guidance",
  CONVERSATION_TURN: "Voice Check-In",
  CLOSED_DOOR_UNACCOUNTED: "Closed Door",
  CLOSED_DOOR_RESCIND: "All Clear",
  MEDICATION_VERIFIED: "Medication Taken",
  MEDICATION_MISSED: "Medication Missed",
  LOW_BATTERY: "Battery",
  PROVISIONING_COMPLETE: "Setup",
  PROFILE_UPDATE_PROPOSAL: "Profile Suggestion",
};

function formatCategoryLabel(raw: string): string {
  if (CATEGORY_LABELS[raw]) {
    return CATEGORY_LABELS[raw];
  }
  return raw
    .toLowerCase()
    .split("_")
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

function formatEpoch(epochSec: number): string {
  const d = new Date(epochSec * 1000);
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function EventsScreen({ events }: EventsScreenProps) {
  const [filter, setFilter] = useState<FilterOption>("ALL");

  // Map rescinded_event_id -> true whenever a CLOSED_DOOR_RESCIND INFO arrives
  const rescindedIds = useMemo(() => {
    const ids = new Set<string>();
    for (const evt of events) {
      const target = evt.metadata?.rescinded_event_id;
      if (evt.category === "CLOSED_DOOR_RESCIND" && typeof target === "string") {
        ids.add(target);
      }
    }
    return ids;
  }, [events]);

  const filtered = useMemo(() => {
    if (filter === "ALL") return events;
    return events.filter((e) => e.severity === filter);
  }, [events, filter]);

  const renderItem = ({ item }: { item: CloudEventDoc }) => {
    const isRescinded = rescindedIds.has(item.event_id);
    const sevStyle =
      item.severity === "CRITICAL"
        ? { fg: COLORS.danger, bg: COLORS.dangerSoft }
        : item.severity === "ADVISORY"
        ? { fg: COLORS.warning, bg: COLORS.warningSoft }
        : { fg: COLORS.primary, bg: COLORS.primarySoft };

    return (
      <View
        style={[
          styles.card,
          { borderLeftWidth: 4, borderLeftColor: isRescinded ? COLORS.success : sevStyle.fg },
        ]}
      >
        <View style={styles.topRow}>
          <View style={[styles.sevPill, { backgroundColor: sevStyle.bg }]}>
            <Text style={[styles.sevText, { color: sevStyle.fg }]}>
              {item.severity}
            </Text>
          </View>
          <Text style={styles.catText} numberOfLines={1}>
            {formatCategoryLabel(item.category)}
          </Text>
          <Text style={styles.timeText}>{formatEpoch(item.timestamp_epoch)}</Text>
        </View>

        <Text style={[styles.title, isRescinded && styles.rescindedTitle]}>
          {item.title}
        </Text>
        <Text style={styles.summary}>{item.summary}</Text>

        {isRescinded ? (
          <View style={styles.tagRow}>
            <View style={styles.rescindPill}>
              <Ionicons name="checkmark-circle" size={14} color={COLORS.success} />
              <Text style={styles.rescindText}>Cleared Automatically</Text>
            </View>
          </View>
        ) : null}
      </View>
    );
  };

  return (
    <View style={styles.container}>
      <View style={styles.filterRow}>
        {(["ALL", "CRITICAL", "ADVISORY", "INFO"] as FilterOption[]).map((opt) => (
          <Pressable
            key={opt}
            style={[styles.chip, filter === opt && styles.chipActive]}
            onPress={() => setFilter(opt)}
          >
            <Text style={[styles.chipText, filter === opt && styles.chipTextActive]}>
              {opt}
            </Text>
          </Pressable>
        ))}
      </View>

      <FlatList
        data={filtered}
        keyExtractor={(item, idx) => item.event_id || String(idx)}
        renderItem={renderItem}
        contentContainerStyle={styles.listContent}
        ListEmptyComponent={
          <View style={styles.emptyBox}>
            <Ionicons name="notifications" size={36} color={COLORS.textMuted} />
            <Text style={styles.emptyTitle}>No alerts in this filter</Text>
            <Text style={styles.emptySub}>
              Live events from MediBot appear here automatically.
            </Text>
          </View>
        }
      />
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: COLORS.bg },
  filterRow: {
    flexDirection: "row",
    gap: 8,
    paddingHorizontal: 16,
    paddingVertical: 12,
    backgroundColor: COLORS.surface,
    borderBottomWidth: 1,
    borderBottomColor: COLORS.border,
  },
  chip: {
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 20,
    backgroundColor: COLORS.surfaceMuted,
  },
  chipActive: { backgroundColor: COLORS.primary },
  chipText: { fontSize: 12, fontWeight: "700", color: COLORS.textSecondary },
  chipTextActive: { color: COLORS.white },
  listContent: { padding: 16, gap: 12, paddingBottom: 32 },
  card: {
    backgroundColor: COLORS.surface,
    borderRadius: 12,
    padding: 14,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  topRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    marginBottom: 8,
  },
  sevPill: { paddingHorizontal: 8, paddingVertical: 3, borderRadius: 6 },
  sevText: { fontSize: 11, fontWeight: "800" },
  catText: { fontSize: 12, fontWeight: "600", color: COLORS.textSecondary, flex: 1 },
  timeText: { fontSize: 11, color: COLORS.textMuted },
  title: { fontSize: 15, fontWeight: "700", color: COLORS.textPrimary },
  rescindedTitle: { textDecorationLine: "line-through", color: COLORS.textSecondary },
  summary: { fontSize: 13, color: COLORS.textSecondary, marginTop: 4, lineHeight: 19 },
  tagRow: { flexDirection: "row", flexWrap: "wrap", gap: 6, marginTop: 10 },
  rescindPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    backgroundColor: COLORS.successSoft,
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 6,
  },
  rescindText: { fontSize: 11, fontWeight: "700", color: COLORS.success },
  emptyBox: { alignItems: "center", paddingTop: 64, paddingHorizontal: 32 },
  emptyTitle: {
    fontSize: 16,
    fontWeight: "700",
    color: COLORS.textPrimary,
    marginTop: 12,
  },
  emptySub: {
    fontSize: 13,
    color: COLORS.textSecondary,
    textAlign: "center",
    marginTop: 4,
  },
});