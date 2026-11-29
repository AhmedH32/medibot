import React, { useRef, useState } from "react";
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Linking,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import {
  CameraView,
  useCameraPermissions,
  type BarcodeScanningResult,
} from "expo-camera";
import QRCode from "react-native-qrcode-svg";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import {
  hashPairPin,
  registerRobotRoot,
  verifyRobotPairing,
} from "../services/firebase";
import type { ProvisioningQrPayload } from "../types/contract";
import { COLORS } from "../theme";

interface PairScreenProps {
  onPaired: (robotId: string, pairPinHash: string) => Promise<void>;
}

type PairMode = "provision" | "join";
type ScanTarget = "wifi" | "robot";

/** Parses standard router / Android "Share Wi-Fi" QR codes: WIFI:T:WPA;S:<ssid>;P:<psk>;; */
function parseWifiQr(raw: string): { ssid: string; psk: string } | null {
  const trimmed = raw.trim();
  if (!/^WIFI:/i.test(trimmed)) {
    return null;
  }
  const body = trimmed.slice(5);
  const fields: Record<string, string> = {};
  let token = "";
  let escaped = false;

  const commit = (segment: string) => {
    const colonIdx = segment.indexOf(":");
    if (colonIdx <= 0) return;
    const key = segment.slice(0, colonIdx).toUpperCase();
    const val = segment.slice(colonIdx + 1);
    fields[key] = val;
  };

  for (let i = 0; i < body.length; i++) {
    const ch = body[i];
    if (escaped) {
      token += ch;
      escaped = false;
      continue;
    }
    if (ch === "\\") {
      escaped = true;
      continue;
    }
    if (ch === ";") {
      commit(token);
      token = "";
      continue;
    }
    token += ch;
  }
  if (token) commit(token);

  const ssid = (fields.S ?? "").trim();
  if (!ssid) return null;
  return { ssid, psk: fields.P ?? "" };
}

export function PairScreen({ onPaired }: PairScreenProps) {
  const insets = useSafeAreaInsets();
  const [mode, setMode] = useState<PairMode>("provision");

  // Provisioning state
  const [ssid, setSsid] = useState("");
  const [psk, setPsk] = useState("");
  const [showPsk, setShowPsk] = useState(false);
  const [provRobotId, setProvRobotId] = useState("medibot_alex_01");
  const [provPin, setProvPin] = useState("");
  const [generatedQr, setGeneratedQr] = useState<string | null>(null);
  const [generatedHash, setGeneratedHash] = useState<string | null>(null);

  // Join existing state
  const [joinRobotId, setJoinRobotId] = useState("medibot_alex_01");
  const [joinPin, setJoinPin] = useState("");

  // Camera QR scanner state
  const [scannerOpen, setScannerOpen] = useState(false);
  const [scanTarget, setScanTarget] = useState<ScanTarget>("robot");
  const [permission, requestPermission] = useCameraPermissions();
  const [cameraNeedsSettings, setCameraNeedsSettings] = useState(false);
  const scanLockRef = useRef(false);

  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);

  const isValidPin = (val: string): boolean => /^\d{6}$/.test(val.trim());

  const handleRandomPin = () => {
    const pin = String(Math.floor(100000 + Math.random() * 900000));
    setProvPin(pin);
    setGeneratedQr(null);
    setErrorMsg(null);
    setCameraNeedsSettings(false);
  };

  const handleGenerateQr = async () => {
    setErrorMsg(null);
    setInfoMsg(null);
    setCameraNeedsSettings(false);
    const cleanSsid = ssid.trim();
    const cleanId = provRobotId.trim();
    const cleanPin = provPin.trim();

    if (!cleanSsid) {
      setErrorMsg("Enter or scan your home Wi-Fi network name (SSID).");
      return;
    }
    if (!cleanId || /\s/.test(cleanId)) {
      setErrorMsg("Robot ID must be non-empty with no spaces (e.g., medibot_alex_01).");
      return;
    }
    if (!isValidPin(cleanPin)) {
      setErrorMsg("Pairing PIN must be exactly 6 digits.");
      return;
    }

    setBusy(true);
    try {
      const pinHash = await hashPairPin(cleanPin);
      await registerRobotRoot(cleanId, pinHash);

      const payload: ProvisioningQrPayload = {
        type: "MEDIBOT_PROVISION_V1",
        ssid: cleanSsid,
        psk,
        robot_id: cleanId,
        pair_pin: cleanPin,
      };
      setGeneratedQr(JSON.stringify(payload));
      setGeneratedHash(pinHash);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to register robot in Firestore."
      );
    } finally {
      setBusy(false);
    }
  };

  const handleFinishProvisioning = async () => {
    if (!generatedHash) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      await onPaired(provRobotId.trim(), generatedHash);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not save session.");
    } finally {
      setBusy(false);
    }
  };

  const handleJoinExisting = async () => {
    setErrorMsg(null);
    setInfoMsg(null);
    setCameraNeedsSettings(false);
    const cleanId = joinRobotId.trim();
    const cleanPin = joinPin.trim();

    if (!cleanId) {
      setErrorMsg("Enter the Robot ID from MediBot's rear sticker.");
      return;
    }
    if (!isValidPin(cleanPin)) {
      setErrorMsg("Enter the 6-digit family pairing PIN.");
      return;
    }

    setBusy(true);
    try {
      const res = await verifyRobotPairing(cleanId, cleanPin);
      if (!res.ok) {
        setErrorMsg(res.reason || "Pairing failed.");
        return;
      }
      await onPaired(cleanId, res.pairPinHash);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Could not connect to Firestore."
      );
    } finally {
      setBusy(false);
    }
  };

  const openScanner = async (target: ScanTarget) => {
    setErrorMsg(null);
    setInfoMsg(null);
    setCameraNeedsSettings(false);
    if (!permission?.granted) {
      const res = await requestPermission();
      if (!res.granted) {
        setCameraNeedsSettings(!res.canAskAgain);
        setErrorMsg(
          res.canAskAgain
            ? "Camera permission is required to scan QR codes."
            : "Camera access was denied. Enable Camera in App Settings to scan QR codes."
        );
        return;
      }
    }
    setScanTarget(target);
    scanLockRef.current = false;
    setScannerOpen(true);
  };

  const handleBarcodeScanned = (event: BarcodeScanningResult) => {
    if (scanLockRef.current) return;
    scanLockRef.current = true;
    setScannerOpen(false);

    if (scanTarget === "wifi") {
      const wifi = parseWifiQr(event.data);
      if (wifi) {
        setSsid(wifi.ssid);
        setPsk(wifi.psk);
        setGeneratedQr(null);
        setInfoMsg(`Auto-filled Wi-Fi "${wifi.ssid}" from QR code.`);
        return;
      }
      setErrorMsg(
        "QR was not a standard Wi-Fi QR. Scan your router sticker or another phone's Wi-Fi Share QR."
      );
      return;
    }

    try {
      const parsed = JSON.parse(event.data) as Partial<ProvisioningQrPayload>;
      if (parsed.robot_id) setJoinRobotId(String(parsed.robot_id));
      if (parsed.pair_pin) setJoinPin(String(parsed.pair_pin));
      if (!parsed.robot_id && !parsed.pair_pin) {
        setErrorMsg("Scanned QR did not contain robot_id or pair_pin fields.");
      } else {
        setInfoMsg("Auto-filled robot credentials from sticker QR.");
      }
    } catch {
      setErrorMsg("Scanned QR is not valid MediBot JSON.");
    }
  };

  return (
    <View style={[styles.root, { paddingTop: insets.top }]}>
      <KeyboardAvoidingView
        style={styles.flex}
        behavior={Platform.OS === "ios" ? "padding" : undefined}
      >
        <ScrollView
          style={styles.container}
          contentContainerStyle={[
            styles.content,
            { paddingTop: 16, paddingBottom: insets.bottom + 32 },
          ]}
          keyboardShouldPersistTaps="handled"
        >
          <View style={styles.header}>
            <View style={styles.logoCircle}>
              <Ionicons name="medkit" size={28} color={COLORS.white} />
            </View>
            <Text style={styles.title}>MediBot Companion</Text>
            <Text style={styles.subtitle}>
              Connect your home robot or join an already paired MediBot.
            </Text>
          </View>

          <View style={styles.segmentWrap}>
            <Pressable
              style={[styles.segmentBtn, mode === "provision" && styles.segmentBtnActive]}
              onPress={() => {
                setMode("provision");
                setErrorMsg(null);
                setInfoMsg(null);
                setCameraNeedsSettings(false);
              }}
            >
              <Text
                style={[
                  styles.segmentText,
                  mode === "provision" && styles.segmentTextActive,
                ]}
              >
                Setup New Robot (QR)
              </Text>
            </Pressable>
            <Pressable
              style={[styles.segmentBtn, mode === "join" && styles.segmentBtnActive]}
              onPress={() => {
                setMode("join");
                setErrorMsg(null);
                setInfoMsg(null);
                setCameraNeedsSettings(false);
              }}
            >
              <Text
                style={[
                  styles.segmentText,
                  mode === "join" && styles.segmentTextActive,
                ]}
              >
                Join Existing
              </Text>
            </Pressable>
          </View>

          {errorMsg ? (
            <View style={styles.errorBox}>
              <View style={styles.errorRow}>
                <Ionicons name="warning" size={18} color={COLORS.danger} />
                <Text style={styles.errorText}>{errorMsg}</Text>
              </View>
              {cameraNeedsSettings ? (
                <Pressable
                  style={styles.settingsBtn}
                  onPress={() => {
                    setCameraNeedsSettings(false);
                    setErrorMsg(null);
                    void Linking.openSettings();
                  }}
                >
                  <Ionicons name="settings-outline" size={15} color={COLORS.white} />
                  <Text style={styles.settingsBtnText}>Open App Settings</Text>
                </Pressable>
              ) : null}
            </View>
          ) : null}

          {infoMsg ? (
            <View style={styles.infoBox}>
              <Ionicons name="checkmark-circle" size={18} color={COLORS.success} />
              <Text style={styles.infoText}>{infoMsg}</Text>
            </View>
          ) : null}

          {mode === "provision" ? (
            <View style={styles.card}>
              <Text style={styles.sectionTitle}>1. Home Wi-Fi &amp; Robot Sticker</Text>
              <Text style={styles.helperText}>
                Scan your router&apos;s Wi-Fi QR (or Android Wi-Fi Share QR) to auto-fill,
                or type credentials below.
              </Text>

              <Pressable
                style={styles.outlineBtn}
                onPress={() => openScanner("wifi")}
              >
                <Ionicons name="wifi" size={18} color={COLORS.primary} />
                <Text style={styles.outlineBtnText}>Scan Router / Wi-Fi Share QR</Text>
              </Pressable>

              <Text style={styles.label}>Home Wi-Fi Name (SSID)</Text>
              <TextInput
                style={styles.input}
                placeholder="e.g. Home_5G"
                placeholderTextColor={COLORS.textMuted}
                autoCapitalize="none"
                autoCorrect={false}
                value={ssid}
                onChangeText={(t) => {
                  setSsid(t);
                  setGeneratedQr(null);
                }}
              />

              <Text style={styles.label}>Wi-Fi Password</Text>
              <View style={styles.passwordRow}>
                <TextInput
                  style={[styles.input, styles.passwordInput]}
                  placeholder="Wi-Fi password"
                  placeholderTextColor={COLORS.textMuted}
                  secureTextEntry={!showPsk}
                  autoCapitalize="none"
                  autoCorrect={false}
                  value={psk}
                  onChangeText={(t) => {
                    setPsk(t);
                    setGeneratedQr(null);
                  }}
                />
                <Pressable
                  style={styles.eyeBtn}
                  onPress={() => setShowPsk((v) => !v)}
                >
                  <Ionicons
                    name={showPsk ? "eye-off" : "eye"}
                    size={20}
                    color={COLORS.textSecondary}
                  />
                </Pressable>
              </View>

              <Text style={styles.label}>Robot ID (Rear Chassis Sticker)</Text>
              <TextInput
                style={styles.input}
                placeholder="medibot_alex_01"
                placeholderTextColor={COLORS.textMuted}
                autoCapitalize="none"
                autoCorrect={false}
                value={provRobotId}
                onChangeText={(t) => {
                  setProvRobotId(t);
                  setGeneratedQr(null);
                }}
              />

              <View style={styles.pinLabelRow}>
                <Text style={styles.label}>6-Digit Family Pairing PIN</Text>
                <Pressable onPress={handleRandomPin}>
                  <Text style={styles.randomLink}>Generate Random PIN</Text>
                </Pressable>
              </View>
              <TextInput
                style={styles.input}
                placeholder="e.g. 739204"
                placeholderTextColor={COLORS.textMuted}
                keyboardType="number-pad"
                maxLength={6}
                value={provPin}
                onChangeText={(t) => {
                  setProvPin(t.replace(/[^0-9]/g, ""));
                  setGeneratedQr(null);
                }}
              />

              <Pressable
                style={[styles.primaryBtn, busy && styles.disabledBtn]}
                disabled={busy}
                onPress={handleGenerateQr}
              >
                {busy ? (
                  <ActivityIndicator color={COLORS.white} />
                ) : (
                  <>
                    <Ionicons name="qr-code" size={18} color={COLORS.white} />
                    <Text style={styles.primaryBtnText}>
                      Generate Setup QR &amp; Register
                    </Text>
                  </>
                )}
              </Pressable>

              {generatedQr ? (
                <View style={styles.qrBlock}>
                  <Text style={styles.qrHeading}>
                    2. Hold This QR in Front of MediBot&apos;s Camera
                  </Text>
                  <View style={styles.qrFrame}>
                    <QRCode
                      value={generatedQr}
                      size={220}
                      backgroundColor="#FFFFFF"
                      color="#0F172A"
                    />
                  </View>
                  <Text style={styles.qrHint}>
                    Wait until MediBot announces &quot;Wi-Fi is connected&quot;, then continue
                    to the live dashboard.
                  </Text>
                  <Pressable
                    style={[styles.successBtn, busy && styles.disabledBtn]}
                    disabled={busy}
                    onPress={handleFinishProvisioning}
                  >
                    <Ionicons name="checkmark-circle" size={18} color={COLORS.white} />
                    <Text style={styles.primaryBtnText}>Continue to Live Dashboard</Text>
                  </Pressable>
                </View>
              ) : null}
            </View>
          ) : (
            <View style={styles.card}>
              <Text style={styles.sectionTitle}>Join an Existing MediBot</Text>
              <Text style={styles.helperText}>
                Enter the Robot ID and 6-digit PIN from MediBot&apos;s rear sticker, or scan
                the sticker QR code.
              </Text>

              <Pressable
                style={styles.outlineBtn}
                onPress={() => openScanner("robot")}
              >
                <Ionicons name="camera" size={18} color={COLORS.primary} />
                <Text style={styles.outlineBtnText}>Scan Rear Chassis QR</Text>
              </Pressable>

              <Text style={styles.label}>Robot ID</Text>
              <TextInput
                style={styles.input}
                placeholder="medibot_alex_01"
                placeholderTextColor={COLORS.textMuted}
                autoCapitalize="none"
                autoCorrect={false}
                value={joinRobotId}
                onChangeText={setJoinRobotId}
              />

              <Text style={styles.label}>6-Digit Family Pairing PIN</Text>
              <TextInput
                style={styles.input}
                placeholder="6-digit PIN"
                placeholderTextColor={COLORS.textMuted}
                keyboardType="number-pad"
                maxLength={6}
                secureTextEntry
                value={joinPin}
                onChangeText={(t) => setJoinPin(t.replace(/[^0-9]/g, ""))}
              />

              <Pressable
                style={[styles.primaryBtn, busy && styles.disabledBtn]}
                disabled={busy}
                onPress={handleJoinExisting}
              >
                {busy ? (
                  <ActivityIndicator color={COLORS.white} />
                ) : (
                  <>
                    <Ionicons name="shield-checkmark" size={18} color={COLORS.white} />
                    <Text style={styles.primaryBtnText}>Verify PIN &amp; Connect</Text>
                  </>
                )}
              </Pressable>
            </View>
          )}
        </ScrollView>
      </KeyboardAvoidingView>

      {/* Camera QR Scanner Modal */}
      <Modal
        visible={scannerOpen}
        animationType="slide"
        onRequestClose={() => setScannerOpen(false)}
      >
        <View style={styles.scannerContainer}>
          <CameraView
            style={StyleSheet.absoluteFill}
            facing="back"
            barcodeScannerSettings={{ barcodeTypes: ["qr"] }}
            onBarcodeScanned={handleBarcodeScanned}
          />
          <View style={[styles.scannerOverlay, { paddingTop: insets.top + 16 }]}>
            <Pressable
              style={styles.scannerCloseBtn}
              onPress={() => setScannerOpen(false)}
            >
              <Ionicons name="close" size={24} color={COLORS.white} />
            </Pressable>
            <Text style={styles.scannerLabel}>
              {scanTarget === "wifi"
                ? "Scan Router or Android Wi-Fi Share QR"
                : "Point camera at MediBot's pairing QR code"}
            </Text>
          </View>
        </View>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: COLORS.bg },
  flex: { flex: 1 },
  container: { flex: 1, backgroundColor: COLORS.bg },
  content: { paddingHorizontal: 18 },
  header: { alignItems: "center", marginBottom: 20 },
  logoCircle: {
    width: 56,
    height: 56,
    borderRadius: 28,
    backgroundColor: COLORS.primary,
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 10,
  },
  title: { fontSize: 24, fontWeight: "800", color: COLORS.textPrimary },
  subtitle: {
    fontSize: 14,
    color: COLORS.textSecondary,
    textAlign: "center",
    marginTop: 4,
  },
  segmentWrap: {
    flexDirection: "row",
    backgroundColor: COLORS.surfaceMuted,
    borderRadius: 12,
    padding: 4,
    marginBottom: 14,
  },
  segmentBtn: {
    flex: 1,
    paddingVertical: 10,
    borderRadius: 9,
    alignItems: "center",
  },
  segmentBtnActive: {
    backgroundColor: COLORS.surface,
    shadowColor: "#000",
    shadowOpacity: 0.06,
    shadowRadius: 4,
    elevation: 2,
  },
  segmentText: { fontSize: 13, fontWeight: "600", color: COLORS.textSecondary },
  segmentTextActive: { color: COLORS.primary },
  errorBox: {
    backgroundColor: COLORS.dangerSoft,
    borderColor: "#FECACA",
    borderWidth: 1,
    borderRadius: 10,
    padding: 12,
    marginBottom: 14,
  },
  errorRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  errorText: { flex: 1, fontSize: 13, color: COLORS.danger, fontWeight: "500" },
  settingsBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 6,
    backgroundColor: COLORS.danger,
    borderRadius: 8,
    paddingVertical: 9,
    marginTop: 10,
  },
  settingsBtnText: { fontSize: 13, fontWeight: "700", color: COLORS.white },
  infoBox: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    backgroundColor: COLORS.successSoft,
    borderColor: "#A7F3D0",
    borderWidth: 1,
    borderRadius: 10,
    padding: 12,
    marginBottom: 14,
  },
  infoText: { flex: 1, fontSize: 13, color: COLORS.success, fontWeight: "600" },
  card: {
    backgroundColor: COLORS.surface,
    borderRadius: 16,
    padding: 18,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  sectionTitle: { fontSize: 17, fontWeight: "700", color: COLORS.textPrimary },
  helperText: {
    fontSize: 13,
    color: COLORS.textSecondary,
    marginTop: 4,
    marginBottom: 14,
    lineHeight: 18,
  },
  label: {
    fontSize: 13,
    fontWeight: "600",
    color: COLORS.textPrimary,
    marginBottom: 6,
    marginTop: 10,
  },
  pinLabelRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "flex-end",
  },
  randomLink: {
    fontSize: 12,
    fontWeight: "700",
    color: COLORS.primary,
    marginBottom: 6,
  },
  input: {
    backgroundColor: COLORS.surfaceMuted,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 11,
    fontSize: 15,
    color: COLORS.textPrimary,
  },
  passwordRow: { flexDirection: "row", alignItems: "center" },
  passwordInput: { flex: 1, paddingRight: 42 },
  eyeBtn: {
    position: "absolute",
    right: 12,
    padding: 4,
  },
  primaryBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 8,
    backgroundColor: COLORS.primary,
    borderRadius: 12,
    paddingVertical: 14,
    marginTop: 18,
  },
  successBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 8,
    backgroundColor: COLORS.success,
    borderRadius: 12,
    paddingVertical: 14,
    marginTop: 14,
    width: "100%",
  },
  outlineBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 8,
    borderWidth: 1.5,
    borderColor: COLORS.primary,
    backgroundColor: COLORS.primarySoft,
    borderRadius: 12,
    paddingVertical: 12,
    marginBottom: 6,
  },
  outlineBtnText: { fontSize: 14, fontWeight: "700", color: COLORS.primary },
  primaryBtnText: { fontSize: 15, fontWeight: "700", color: COLORS.white },
  disabledBtn: { opacity: 0.6 },
  qrBlock: {
    marginTop: 20,
    paddingTop: 18,
    borderTopWidth: 1,
    borderTopColor: COLORS.border,
    alignItems: "center",
  },
  qrHeading: {
    fontSize: 15,
    fontWeight: "700",
    color: COLORS.textPrimary,
    marginBottom: 14,
    textAlign: "center",
  },
  qrFrame: {
    padding: 16,
    backgroundColor: "#FFFFFF",
    borderRadius: 16,
    borderWidth: 2,
    borderColor: COLORS.textPrimary,
  },
  qrHint: {
    fontSize: 13,
    color: COLORS.textSecondary,
    textAlign: "center",
    marginTop: 12,
    lineHeight: 18,
  },
  scannerContainer: { flex: 1, backgroundColor: "#000" },
  scannerOverlay: {
    paddingHorizontal: 20,
    alignItems: "center",
  },
  scannerCloseBtn: {
    alignSelf: "flex-end",
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: "rgba(15,23,42,0.7)",
    alignItems: "center",
    justifyContent: "center",
  },
  scannerLabel: {
    marginTop: 20,
    color: COLORS.white,
    fontSize: 15,
    fontWeight: "700",
    textAlign: "center",
    backgroundColor: "rgba(15,23,42,0.75)",
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: 10,
  },
});