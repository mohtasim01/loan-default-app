# ---------------------------------------------------------------------------
# Frontend image, built in TWO stages ("multi-stage build"):
#   Stage 1 (node)  : compile the Angular app into static HTML/JS/CSS
#   Stage 2 (nginx) : serve those static files; Node is NOT in the final image
# Build:  docker build -t loan-default-frontend ./frontend
# ---------------------------------------------------------------------------

# ---------- Stage 1: build ----------
FROM node:24-alpine AS build
WORKDIR /app

# Copy package files first so "npm ci" is cached until dependencies change
COPY package.json package-lock.json ./
RUN npm ci

# Copy the source code and make a production build -> dist/frontend/browser
COPY . .
RUN npx ng build --configuration production

# ---------- Stage 2: serve ----------
FROM nginx:1.27-alpine

# Our nginx settings: serve the app and forward /api/* to the backend container
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Take ONLY the built files from stage 1
COPY --from=build /app/dist/frontend/browser /usr/share/nginx/html

EXPOSE 80
# The nginx base image already starts nginx, so no CMD is needed
