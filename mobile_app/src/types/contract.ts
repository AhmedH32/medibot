export type RobotModeString =
  | "PROVISIONING"
  | "IDLE_STANDBY"
  | "SAFE_FOLLOWING"
  | "ACTIVE_DIALOGUE"
  | "MEDICATION_CHECK"
  | "CLOSED_DOOR_WATCH"
  | "CRITICAL_MEDICAL_HOLD"
  | "VOCAL_TRIAGE_CHECK"
  | "FALL_VERIFYING"
  | "EMERGENCY_FALL_LOCK";

export type EventSeverity = "INFO" | "ADVISORY" | "CRITICAL";

export interface ProvisioningQrPayload {
  type: "MEDIBOT_PROVISION_V1";
  ssid: string;
  psk: string;
  robot_id: string;
  pair_pin: string;
}

export interface RobotRootDoc {
  robot_id: string;
  pair_pin_hash: string;
  updated_epoch: number;
}

export interface ElderProfileDoc {
  updated_epoch: number;
  user_name: string;
  age: number;
  blood_type: string;
  takes_blood_thinners: boolean;
  known_conditions: string[];
  allergies: string[];
  first_aid_kit_location: string;
  primary_family_contact: string;
  daily_digest_note: string;
  pair_pin_hash?: string;
}

export interface RobotStateDoc {
  last_ping_epoch: number;
  battery_pct: number;
  motor_stalled: boolean;
  current_mode: RobotModeString;
  user_visible: boolean;
  sonar_min_cm: number;
}

export interface CloudEventDoc {
  event_id: string;
  timestamp_epoch: number;
  severity: EventSeverity;
  category: string;
  title: string;
  summary: string;
  rescindable: boolean;
  metadata: Record<string, string | number | boolean | null>;
}

export interface MedicationScheduleItem {
  schedule_id: string;
  medication_name: string;
  dosage_instructions: string;
  scheduled_time_24h: string; // "HH:MM" 24h format
  enabled: boolean;
  verification_timeout_sec: number;
}

export interface MedicationSchedulesDoc {
  schedules: MedicationScheduleItem[];
  updated_epoch?: number;
  pair_pin_hash?: string;
}

export type ResetCommandType =
  | "RESET_EMERGENCY_FALL_LOCK"
  | "CLEAR_CRITICAL_MEDICAL_HOLD";

export interface ResetCommandDoc {
  request_id: string;
  command: ResetCommandType;
  pair_pin_hash: string;
  requested_epoch: number;
  requested_by_device: string;
  status: "PENDING" | "ACKNOWLEDGED" | "REJECTED";
  handled_epoch?: number;
}

export interface FcmTokenDoc {
  device_id: string;
  fcm_token: string;
  platform: "android" | "ios" | "web";
  pair_pin_hash: string;
  updated_epoch: number;
}

export interface PairedRobotSession {
  robotId: string;
  pairPinHash: string;
  deviceId: string;
}

export const DEAD_MAN_OFFLINE_THRESHOLD_SEC = 360;

export const DEFAULT_ELDER_PROFILE: ElderProfileDoc = {
  updated_epoch: 0,
  user_name: "Grandpa Hassan",
  age: 78,
  blood_type: "O+",
  takes_blood_thinners: false,
  known_conditions: ["Hypertension"],
  allergies: [],
  first_aid_kit_location: "the top drawer of the hallway cabinet",
  primary_family_contact: "Sara (Daughter)",
  daily_digest_note: "Feeling comfortable at home.",
};