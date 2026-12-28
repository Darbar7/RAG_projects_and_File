-- Run this once in Supabase SQL Editor.
-- The table has RLS enabled and intentionally has no public policies.
-- Only the server-side service-role key should access it. Never expose that key in the browser.

create extension if not exists pgcrypto;

create table if not exists public.app_users (
    id uuid primary key default gen_random_uuid(),
    identifier text not null unique,
    channel text not null check (channel in ('email', 'mobile')),
    name text not null default '',
    password_salt text not null,
    password_hash text not null,
    otp_salt text,
    otp_hash text,
    otp_expires_at bigint,
    otp_purpose text,
    created_at timestamptz not null default now()
);

alter table public.app_users enable row level security;
-- Do not add anon/authenticated policies for this table.
