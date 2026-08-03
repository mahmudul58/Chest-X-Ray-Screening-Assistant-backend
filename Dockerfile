# Step 1: Build using Maven
FROM maven:3.8.6-eclipse-temurin-17 AS builder
WORKDIR /app
COPY . .
RUN mvn clean package -DskipTests

# Step 2: Run Application
FROM eclipse-temurin:17-jre-alpine
WORKDIR /app

# specific shaded jar-টি কপি করা হচ্ছে (original- বাদ দিয়ে)
COPY --from=builder /app/target/Covid_pneumonia-1.0-SNAPSHOT.jar server.jar

# Model file copy
COPY xray_feature_model.model /app/

EXPOSE 8080

CMD ["java", "-Xmx400m", "-jar", "server.jar"]
