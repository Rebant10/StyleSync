import nodemailer from "nodemailer";
import { config } from "../config.js";

let transport = null;
function smtp() {
  if (!config.smtp.host) return null;
  if (!transport) {
    transport = nodemailer.createTransport({
      host: config.smtp.host,
      port: config.smtp.port,
      secure: config.smtp.port === 465,
      auth: config.smtp.user ? { user: config.smtp.user, pass: config.smtp.pass } : undefined,
    });
  }
  return transport;
}

export const emailDelivery = () => (config.smtp.host ? "smtp" : "console");

const PURPOSE = {
  verify: { subject: "Your StyleSync verification code", lead: "Use this code to confirm your email and finish creating your StyleSync account." },
  reset: { subject: "Reset your StyleSync password", lead: "Use this code to set a new password for your StyleSync account." },
};

/** Sends a one-time code. Without SMTP settings the code is printed to the server console instead. */
export async function sendCode(to, code, purpose = "verify") {
  const p = PURPOSE[purpose] || PURPOSE.verify;
  const t = smtp();
  if (!t) {
    console.log(`\n[mail] No SMTP configured — ${purpose} code for ${to}: ${code}\n`);
    return "console";
  }
  const minutes = Math.round(config.otpTtlMs / 60000);
  await t.sendMail({
    from: config.smtp.from,
    to,
    subject: p.subject,
    text: `${p.lead}\n\nCode: ${code}\n\nIt expires in ${minutes} minutes. If you didn't ask for this, ignore this email — nobody can use your address without the code.`,
    html: `<div style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:420px;margin:auto;padding:24px;color:#14121c">
  <h2 style="margin:0 0 8px">StyleSync</h2>
  <p style="margin:0 0 16px;line-height:1.5">${p.lead}</p>
  <p style="font-size:32px;font-weight:700;letter-spacing:8px;margin:0 0 16px">${code}</p>
  <p style="margin:0;color:#6b6878;font-size:13px;line-height:1.5">It expires in ${minutes} minutes. If you didn't ask for this, ignore this email — nobody can use your address without the code.</p>
</div>`,
  });
  return "smtp";
}
