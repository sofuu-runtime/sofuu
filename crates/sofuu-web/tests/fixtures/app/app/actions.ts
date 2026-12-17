"use server";

export async function add(a: number, b: number) {
  return a + b;
}

export async function greet(name: string) {
  return "Hello, " + name;
}
